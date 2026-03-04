"""Entry point for the ElevenLabs real-time voice assistant."""

from __future__ import annotations

import asyncio
import logging

from config import PipelineConfig
from pipeline.orchestrator import Orchestrator


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


async def async_main() -> None:
    cfg = PipelineConfig()
    cfg.validate()
    orchestrator = Orchestrator(cfg)
    await orchestrator.run()


def main() -> None:
    configure_logging()
    try:
        asyncio.run(async_main())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
