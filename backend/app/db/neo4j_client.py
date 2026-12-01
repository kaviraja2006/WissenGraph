"""Async connection to Neo4j AuraDB."""

import asyncio
import logging
from typing import Any

import certifi
from neo4j import AsyncDriver, AsyncGraphDatabase, AsyncSession, TrustCustomCAs
from neo4j.exceptions import AuthError, ServiceUnavailable

from app.config import Settings
from app.models import ComponentHealth

logger = logging.getLogger(__name__)

# "+s" schemes verify the server with the operating system's CA store, which on some
# Windows machines lacks the authority AuraDB's certificate chains to. Switching to the
# plain scheme with an explicit CA bundle keeps full certificate verification.
# AuraDB and the network path to it drop idle connections. Retire pooled connections early and
# test any that sat idle before reusing them, so a query never starts on a dead socket.
MAX_CONNECTION_LIFETIME_SECONDS = 240
LIVENESS_CHECK_SECONDS = 20

# AuraDB Free pauses an instance after about 72 hours without activity, and (per Neo4j's
# documentation for the free tier) only a write counts. This writes and deletes a throwaway
# node with its own label, so it leaves nothing behind and never touches :Concept data.
KEEP_ALIVE_QUERY = "CREATE (k:KeepAlive {ts: timestamp()}) DELETE k"

_SECURE_SCHEMES = {"neo4j+s://": "neo4j://", "bolt+s://": "bolt://"}


def driver_target(uri: str) -> tuple[str, dict[str, Any]]:
    """Return the URI and extra driver options that verify TLS with certifi's CA bundle."""
    for secure, plain in _SECURE_SCHEMES.items():
        if uri.startswith(secure):
            return plain + uri[len(secure):], {
                "encrypted": True,
                "trusted_certificates": TrustCustomCAs(certifi.where()),
            }
    return uri, {}


class Neo4jClient:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._driver: AsyncDriver | None = None

    @property
    def is_configured(self) -> bool:
        s = self._settings
        return bool(s.neo4j_uri and s.neo4j_username and s.neo4j_password)

    @property
    def driver(self) -> AsyncDriver:
        """Create the driver on first use, so the API can start without credentials."""
        if self._driver is None:
            if not self.is_configured:
                raise RuntimeError("Neo4j credentials are missing from .env")
            s = self._settings
            uri, options = driver_target(s.neo4j_uri)
            self._driver = AsyncGraphDatabase.driver(
                uri,
                auth=(s.neo4j_username, s.neo4j_password.get_secret_value()),
                connection_timeout=s.neo4j_timeout_seconds,
                max_connection_lifetime=MAX_CONNECTION_LIFETIME_SECONDS,
                liveness_check_timeout=LIVENESS_CHECK_SECONDS,
                **options,
            )
        return self._driver

    def session(self) -> AsyncSession:
        return self.driver.session(database=self._settings.neo4j_database)

    async def _ping(self) -> None:
        await self.driver.execute_query(
            "RETURN 1", database_=self._settings.neo4j_database
        )

    async def health(self) -> ComponentHealth:
        if not self.is_configured:
            return ComponentHealth(
                status="not_configured",
                detail="Set NEO4J_URI, NEO4J_USERNAME and NEO4J_PASSWORD in .env",
            )
        try:
            await asyncio.wait_for(self._ping(), self._settings.neo4j_timeout_seconds)
        except AuthError:
            return self._failure("Authentication failed: check the username and password")
        except (ServiceUnavailable, TimeoutError):
            return self._failure(
                "AuraDB is unreachable: check NEO4J_URI and that the instance is running"
            )
        except Exception as exc:  # the health route must report, not crash
            return self._failure(f"Neo4j check failed ({type(exc).__name__})")
        return ComponentHealth(status="ok")

    def _failure(self, detail: str) -> ComponentHealth:
        # Only the safe summary is returned; the traceback stays in the server log.
        logger.warning(detail, exc_info=True)
        return ComponentHealth(status="error", detail=detail)

    async def keep_alive(self) -> None:
        """Run a tiny write so AuraDB Free does not pause the instance for inactivity."""
        if not self.is_configured:
            raise RuntimeError("Neo4j credentials are missing from .env")
        async with self.session() as session:
            result = await session.run(KEEP_ALIVE_QUERY)
            await result.consume()  # make sure the write has finished

    async def close(self) -> None:
        if self._driver is not None:
            await self._driver.close()
            self._driver = None


async def keep_alive_loop(client: Neo4jClient, interval_seconds: float) -> None:
    """Call keep_alive() every interval until cancelled. A failure is logged and the loop
    carries on, so a brief outage never stops the keep-alive or the server."""
    while True:
        await asyncio.sleep(interval_seconds)
        try:
            await client.keep_alive()
        except Exception as exc:  # only the type is logged: the message may hold the URI
            logger.warning("AuraDB keep-alive failed (%s)", type(exc).__name__)
