"""Run the opt-in, real-endpoint multi-step pipeline benchmark.

No simulated sleeps or mock model responses are used by this command. It
requires configured OpenAI-compatible target/world models and executes the
registered repository tools against the selected workspace. Unit tests may use
controlled fakes; their timings are not benchmark evidence.
"""

import asyncio

from run_agent_benchmark import main_async


if __name__ == "__main__":
    asyncio.run(main_async())
