"""Compatibility entry point for the opt-in real live-model STE benchmark."""

import asyncio

from run_agent_benchmark import main_async


if __name__ == "__main__":
    asyncio.run(main_async())
