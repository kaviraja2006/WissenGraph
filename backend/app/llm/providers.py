"""Providers for bring-your-own-key: key check, model listing and the approved-model filter.

The provider is chosen from a fixed list and every URL below is a constant: a user can never
point the server at an address of their choosing. A key is only ever sent to its own
provider, is never logged, and never appears in an error message.
"""

import asyncio
import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from fnmatch import fnmatchcase
from functools import lru_cache
from pathlib import Path

import httpx

from app.config import ROOT_DIR
from app.models import ModelOption, Provider

logger = logging.getLogger(__name__)

CATALOG_PATH = ROOT_DIR / "data" / "model_catalog.json"
REQUEST_TIMEOUT = 15.0
MAX_KEY_CHARS = 512


class ProviderError(Exception):
    """A readable failure with the HTTP status the API should answer with."""

    def __init__(self, message: str, status: int) -> None:
        super().__init__(message)
        self.message = message
        self.status = status


@dataclass(frozen=True)
class ProviderInfo:
    id: Provider
    label: str
    litellm_prefix: str
    key_hint: str


PROVIDERS: dict[str, ProviderInfo] = {
    p.id: p
    for p in [
        ProviderInfo("openrouter", "OpenRouter", "openrouter/", "sk-or-…"),
        ProviderInfo("nvidia_nim", "NVIDIA", "nvidia_nim/", "nvapi-…"),
        ProviderInfo("anthropic", "Anthropic (Claude)", "anthropic/", "sk-ant-…"),
        ProviderInfo("openai", "OpenAI", "openai/", "sk-…"),
    ]
}

# --- catalog -------------------------------------------------------------------------


@lru_cache
def load_catalog(path: Path = CATALOG_PATH) -> dict[str, dict[str, list[str]]]:
    with path.open(encoding="utf-8") as f:
        raw = json.load(f)
    return {k: v for k, v in raw.items() if not k.startswith("_")}


def _matches(model_id: str, patterns: list[str]) -> bool:
    mid = model_id.casefold()
    return any(fnmatchcase(mid, p.casefold()) for p in patterns)


def is_approved(provider: str, model_id: str, catalog: dict | None = None) -> bool:
    entry = (catalog or load_catalog()).get(provider)
    if not entry:
        return False
    return _matches(model_id, entry["allow"]) and not _matches(model_id, entry.get("exclude", []))


def _label(model_id: str) -> str:
    return model_id.rsplit("/", 1)[-1]


def filter_models(provider: str, available: list[str], catalog: dict | None = None) -> list[ModelOption]:
    """The intersection of what the provider returned and the approved patterns, with the
    recommended models first (in catalog order) and the rest alphabetical."""
    entry = (catalog or load_catalog()).get(provider)
    if not entry:
        return []
    approved = sorted({m for m in available if is_approved(provider, m, catalog)})
    recommended: list[str] = []
    seen: set[str] = set()
    for pattern in entry.get("recommended", []):
        # newest-looking first within one pattern: ids usually sort by version
        for m in sorted((m for m in approved if _matches(m, [pattern])), reverse=True):
            if m not in seen:
                seen.add(m)
                recommended.append(m)
    first = recommended[0] if recommended else None
    ordered = recommended + [m for m in approved if m not in seen]
    return [ModelOption(id=m, label=_label(m), recommended=(m == first)) for m in ordered]


def target_model(provider: str, model_id: str) -> str:
    """The LiteLLM model string for an approved model."""
    return PROVIDERS[provider].litellm_prefix + model_id


def normalize_key(raw: str | None) -> str:
    """The one place a pasted key is cleaned and sanity-checked, for every route."""
    key = (raw or "").strip()
    if not key or len(key) > MAX_KEY_CHARS or any(c.isspace() or not c.isprintable() for c in key):
        raise ProviderError("That does not look like an API key.", 422)
    return key


class _PublicListCache:
    """Short-lived cache for model lists that do not depend on the key (OpenRouter and NVIDIA
    publish theirs openly). A repeat "Load models" then costs only the key check."""

    def __init__(self, ttl: float = 600.0, clock: Callable[[], float] = time.monotonic) -> None:
        self.ttl, self._clock = ttl, clock
        self._data: dict[str, tuple[float, list[str]]] = {}

    def get(self, name: str) -> list[str] | None:
        hit = self._data.get(name)
        if hit and self._clock() - hit[0] < self.ttl:
            return hit[1]
        self._data.pop(name, None)
        return None

    def put(self, name: str, ids: list[str]) -> None:
        self._data[name] = (self._clock(), ids)

    def clear(self) -> None:
        self._data.clear()


public_lists = _PublicListCache()


# --- key check and model listing -------------------------------------------------------


def _bearer(key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {key}"}


async def _get(client: httpx.AsyncClient, url: str, headers: dict[str, str]) -> httpx.Response:
    try:
        return await client.get(url, headers=headers)
    except httpx.TimeoutException:
        raise ProviderError("The provider took too long to respond. Try again.", 504) from None
    except httpx.HTTPError:
        raise ProviderError("The provider could not be reached. Try again shortly.", 502) from None


def _check(res: httpx.Response, provider: str) -> None:
    """Map a provider answer to a readable error. Bodies are not echoed: they may contain
    fragments of the key."""
    label = PROVIDERS[provider].label
    if res.status_code in (401, 403):
        raise ProviderError(f"{label} rejected this API key.", 401)
    if res.status_code == 402:
        raise ProviderError(f"{label} says this account has no credit.", 402)
    if res.status_code == 429:
        raise ProviderError(f"{label} is rate limiting this key right now. Try again shortly.", 429)
    if res.status_code >= 400:
        logger.warning("%s returned HTTP %s while listing models", provider, res.status_code)
        raise ProviderError(f"{label} returned an error ({res.status_code}).", 502)


def _ids(res: httpx.Response) -> list[str]:
    try:
        return [m["id"] for m in res.json()["data"] if isinstance(m.get("id"), str)]
    except (ValueError, KeyError, TypeError):
        raise ProviderError("The provider returned a model list in an unexpected format.", 502) from None


_SMALL_HINTS = ("nano", "mini", "small", "8b", "7b", "lite")
PROBE_ATTEMPTS = 3


async def _probe_nvidia_key(client: httpx.AsyncClient, api_key: str, ids: list[str]) -> None:
    """Prove an NVIDIA key with a one-token completion on a small approved model, since the
    model list is public. A model that is cold, gone or unavailable moves on to the next."""
    approved = [m.id for m in filter_models("nvidia_nim", ids)]
    approved.sort(key=lambda m: (not any(h in m.casefold() for h in _SMALL_HINTS), m))
    for model_id in approved[:PROBE_ATTEMPTS]:
        try:
            res = await client.post(
                "https://integrate.api.nvidia.com/v1/chat/completions",
                headers=_bearer(api_key),
                json={"model": model_id, "max_tokens": 1, "messages": [{"role": "user", "content": "hi"}]},
            )
        except httpx.TimeoutException:
            continue
        except httpx.HTTPError:
            raise ProviderError("The provider could not be reached. Try again shortly.", 502) from None
        if res.status_code in (401, 403):
            raise ProviderError("NVIDIA rejected this API key.", 401)
        if res.status_code in (402, 429):
            _check(res, "nvidia_nim")
        if res.status_code < 400:
            return
    raise ProviderError("NVIDIA could not confirm this key right now. Try again shortly.", 502)


async def list_available_models(provider: str, api_key: str, client: httpx.AsyncClient) -> list[str]:
    """Verify the key against the provider and return the model ids it offers.

    OpenAI, Anthropic and OpenRouter have an authenticated call, so a successful answer
    proves the key. NVIDIA's model list is public, so the key is proved with a one-token
    completion instead.
    """
    if provider == "openai":
        res = await _get(client, "https://api.openai.com/v1/models", _bearer(api_key))
        _check(res, provider)
        return _ids(res)

    if provider == "anthropic":
        headers = {"x-api-key": api_key, "anthropic-version": "2023-06-01"}
        ids: list[str] = []
        after: str | None = None
        for _ in range(5):  # the list is paged; a handful of pages covers every model
            url = "https://api.anthropic.com/v1/models?limit=100" + (f"&after_id={after}" if after else "")
            res = await _get(client, url, headers)
            _check(res, provider)
            ids += _ids(res)
            body = res.json()
            if not body.get("has_more"):
                break
            after = body.get("last_id")
        return ids

    if provider == "openrouter":
        # /key needs a valid key; /models is public. Run them together and drop the list
        # as soon as the key turns out to be bad.
        models_task = (
            None if public_lists.get(provider) is not None
            else asyncio.create_task(_get(client, "https://openrouter.ai/api/v1/models", {}))
        )
        try:
            _check(await _get(client, "https://openrouter.ai/api/v1/key", _bearer(api_key)), provider)
            if models_task is not None:
                res = await models_task
                _check(res, provider)
                public_lists.put(provider, _ids(res))
        except BaseException:
            if models_task is not None:
                models_task.cancel()
                await asyncio.gather(models_task, return_exceptions=True)
            raise
        return public_lists.get(provider) or []

    if provider == "nvidia_nim":
        ids = public_lists.get(provider)
        if ids is None:
            res = await _get(client, "https://integrate.api.nvidia.com/v1/models", {})
            _check(res, provider)
            ids = _ids(res)
            public_lists.put(provider, ids)
        await _probe_nvidia_key(client, api_key, ids)
        return ids

    raise ProviderError("Unknown provider.", 422)


def make_client() -> httpx.AsyncClient:
    """One client for the whole app, so repeat calls reuse the TCP and TLS connection."""
    return httpx.AsyncClient(timeout=REQUEST_TIMEOUT, follow_redirects=False)


async def verified_models(provider: str, api_key: str, client: httpx.AsyncClient) -> list[ModelOption]:
    """The dropdown contents. Raises ProviderError with a readable message on any failure,
    including an empty result."""
    key = normalize_key(api_key)
    available = await list_available_models(provider, key, client)
    models = filter_models(provider, available)
    if not models:
        raise ProviderError(
            f"The key works, but none of {PROVIDERS[provider].label}'s models are on the approved "
            "list for this app. You can keep using the default model.",
            404,
        )
    return models
