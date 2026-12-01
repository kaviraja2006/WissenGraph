"""Keep a free AuraDB instance from pausing: run one tiny write, then exit.

    python backend/keep_alive.py

Reads NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD (and NEO4J_DATABASE) from .env or from the
environment, so the same script runs on a schedule in CI. Exit code 0 means the write went
through; 1 means it did not. Errors name the problem but never print the URI or password.
"""

import asyncio
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.config import get_settings  # noqa: E402
from app.db.neo4j_client import Neo4jClient  # noqa: E402


async def main() -> int:
    settings = get_settings()
    neo4j = Neo4jClient(settings)
    if not neo4j.is_configured:
        print("Missing configuration: set NEO4J_URI, NEO4J_USERNAME and NEO4J_PASSWORD "
              "(in .env, or as environment variables / repository secrets).", file=sys.stderr)
        return 1
    try:
        await asyncio.wait_for(neo4j.keep_alive(), settings.neo4j_timeout_seconds * 3)
    except Exception as exc:  # the message can contain the URI or credentials: show only the type
        print(f"AuraDB keep-alive failed ({type(exc).__name__}). Check the credentials, and that "
              "the instance is running (resume it in the Aura console if it is paused).", file=sys.stderr)
        return 1
    finally:
        await neo4j.close()
    print("AuraDB keep-alive write succeeded.")
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.ERROR)
    sys.exit(asyncio.run(main()))
