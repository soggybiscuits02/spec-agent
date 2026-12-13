"""Command-line entry points for the explicit OpenAI Chat Completions proxy."""

from __future__ import annotations

import argparse
import asyncio
import os
import re
import sys
from collections.abc import Sequence

from spec_agent.proxy import OpenAIChatCompletionsProxy


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="spec-agent")
    subparsers = parser.add_subparsers(dest="command", required=True)

    serve = subparsers.add_parser("serve", help="run an OpenAI Chat Completions pass-through proxy")
    _add_proxy_options(serve)

    wrap = subparsers.add_parser(
        "wrap", help="run a compatible child command with OPENAI_BASE_URL pointed at the proxy"
    )
    wrap.add_argument("--upstream", required=True, help="upstream API base URL, e.g. https://api.openai.com/v1")
    wrap.add_argument("--host", default="127.0.0.1", help="loopback bind address (default: 127.0.0.1)")
    wrap.add_argument("--max-request-bytes", type=int, default=16 * 1024 * 1024)
    wrap.add_argument("--max-concurrent-requests", type=int, default=32)
    wrap.add_argument("--base-url-env", default="OPENAI_BASE_URL", help="child env var to override")
    wrap.add_argument("command_args", nargs=argparse.REMAINDER, help="child command after --")
    return parser


def _add_proxy_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--upstream", required=True, help="upstream API base URL, e.g. https://api.openai.com/v1")
    parser.add_argument("--host", default="127.0.0.1", help="loopback bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument("--max-request-bytes", type=int, default=16 * 1024 * 1024)
    parser.add_argument("--max-concurrent-requests", type=int, default=32)


def _make_proxy(args: argparse.Namespace, *, port: int | None = None) -> OpenAIChatCompletionsProxy:
    return OpenAIChatCompletionsProxy(
        args.upstream,
        host=args.host,
        port=args.port if port is None else port,
        max_request_bytes=args.max_request_bytes,
        max_concurrent_requests=args.max_concurrent_requests,
    )


async def _serve(args: argparse.Namespace) -> int:
    proxy = _make_proxy(args)
    await proxy.start()
    print(
        f"spec-agent OpenAI Chat Completions proxy listening on {args.host}:{proxy.bound_port}",
        file=sys.stderr,
        flush=True,
    )
    try:
        await proxy.serve_forever()
    except asyncio.CancelledError:
        raise
    except KeyboardInterrupt:
        return 130
    finally:
        await proxy.close()
    return 0


async def _wrap(args: argparse.Namespace) -> int:
    child_command = list(args.command_args)
    if child_command and child_command[0] == "--":
        child_command.pop(0)
    if not child_command:
        raise ValueError("wrap requires a child command after --")
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", args.base_url_env):
        raise ValueError("base-url-env must be an environment variable name")
    if args.host not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("wrap supports loopback only")

    proxy = _make_proxy(args, port=0)
    await proxy.start()
    url_host = f"[{args.host}]" if ":" in args.host and not args.host.startswith("[") else args.host
    base_url = f"http://{url_host}:{proxy.bound_port}/v1"
    env = os.environ.copy()
    env[args.base_url_env] = base_url
    print(f"spec-agent proxy listening at {base_url}", file=sys.stderr, flush=True)
    process: asyncio.subprocess.Process | None = None
    try:
        process = await asyncio.create_subprocess_exec(*child_command, env=env)
        return_code = await process.wait()
        return return_code if return_code >= 0 else 128 + (-return_code)
    finally:
        if process is not None and process.returncode is None:
            # The child inherits the caller's terminal and process group, so it
            # receives terminal-generated signals and retains normal TTY IO.
            process.terminate()
            try:
                await asyncio.wait_for(process.wait(), timeout=3.0)
            except asyncio.TimeoutError:
                process.kill()
                await process.wait()
        await proxy.close()


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "serve":
            return asyncio.run(_serve(args))
        if args.command == "wrap":
            return asyncio.run(_wrap(args))
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError) as exc:
        print(f"spec-agent: {exc}", file=sys.stderr)
        return 2
    parser.error("unknown command")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
