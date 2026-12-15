"""Command-line entry points for explicit OpenAI/Anthropic API proxying."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
from collections.abc import Sequence

from spec_agent.proxy import OpenAIChatCompletionsProxy
from spec_agent.mcp import run_mcp_wrap
from spec_agent.diagnostics import run_doctor


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="spec-agent")
    subparsers = parser.add_subparsers(dest="command", required=True)

    serve = subparsers.add_parser("serve", help="run the loopback OpenAI/Anthropic HTTP proxy")
    _add_proxy_options(serve)

    doctor = subparsers.add_parser(
        "doctor", help="check local installation and workspace configuration without network access"
    )
    doctor.add_argument("--workspace", default=".", help="workspace to check (default: current directory)")
    doctor.add_argument("--protocol", choices=("openai", "anthropic"), default="openai")
    doctor.add_argument("--json", action="store_true", help="print machine-readable JSON diagnostics")

    mcp = subparsers.add_parser(
        "mcp-wrap", help="transparently relay an MCP stdio server and learn completed tool calls"
    )
    mcp.add_argument("--workspace", default=".", help="workspace root used for context fingerprinting")
    mcp.add_argument("--state-file", default=None, help="private Bayesian state file (defaults to SPEC_AGENT_STATE_PATH, then workspace-isolated path)")
    mcp.add_argument("--max-message-bytes", type=int, default=16 * 1024 * 1024)
    mcp.add_argument("--max-pending-calls", type=int, default=2048)
    mcp.add_argument("--summary", action="store_true", help="emit aggregate MCP telemetry to stderr")
    mcp.add_argument("command_args", nargs=argparse.REMAINDER, help="MCP server command after --")

    wrap = subparsers.add_parser(
        "wrap", help="run a child command with its selected API Base URL pointed at the proxy"
    )
    wrap.add_argument("--upstream", required=True, help="upstream API base URL, e.g. https://api.openai.com/v1")
    wrap.add_argument("--host", default="127.0.0.1", help="loopback bind address (default: 127.0.0.1)")
    wrap.add_argument("--max-request-bytes", type=int, default=16 * 1024 * 1024)
    wrap.add_argument("--max-concurrent-requests", type=int, default=32)
    wrap.add_argument("--max-concurrent-prefetches", type=int, default=8, help="maximum active speculative HTTP branches")
    wrap.add_argument("--prefetch-ttl-ms", type=int, default=10_000)
    wrap.add_argument("--parallel-safe-tool", action="append", default=[], help="explicitly allow a tool name for parallel prefetch (repeatable)")
    wrap.add_argument("--max-parallel-tools", type=int, default=4)
    wrap.add_argument("--max-prefetch-branches", type=int, choices=range(1, 17), default=1, help="maximum single-tool speculative candidates (1–16)")
    wrap.add_argument("--prefetch-compute-weight-ms-per-unit", type=float, default=0.0, help="optional gate penalty per speculative branch compute unit")
    wrap.add_argument("--workspace", default=None, help="optional workspace root for shared persistent prediction state")
    wrap.add_argument("--state-path", "--bayesian-state-file", dest="bayesian_state_file", default=None, help="persistent predictor state path shared with mcp-wrap; requires --workspace")
    wrap.add_argument("--protocol", choices=("openai", "anthropic", "auto"), default="openai")
    wrap.add_argument("--base-url-env", default=None, help="override the protocol's default Base URL environment variable")
    wrap.add_argument("--summary", action="store_true", help="print aggregate proxy telemetry to stderr on exit")
    wrap.add_argument("command_args",  nargs=argparse.REMAINDER, help="child command after --")
    return parser


def _add_proxy_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--upstream", required=True, help="upstream API base URL, e.g. https://api.openai.com/v1")
    parser.add_argument("--host", default="127.0.0.1", help="loopback bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument("--max-request-bytes", type=int, default=16 * 1024 * 1024)
    parser.add_argument("--max-concurrent-requests", type=int, default=32)
    parser.add_argument("--max-concurrent-prefetches", type=int, default=8, help="maximum active speculative HTTP branches")
    parser.add_argument("--prefetch-ttl-ms", type=int, default=10_000)
    parser.add_argument("--parallel-safe-tool", action="append", default=[], help="explicitly allow a tool name for parallel prefetch (repeatable)")
    parser.add_argument("--max-parallel-tools", type=int, default=4)
    parser.add_argument("--max-prefetch-branches", type=int, choices=range(1, 17), default=1, help="maximum single-tool speculative candidates (1–16)")
    parser.add_argument("--prefetch-compute-weight-ms-per-unit", type=float, default=0.0, help="optional gate penalty per speculative branch compute unit")
    parser.add_argument("--workspace", default=None, help="optional workspace root for shared persistent prediction state")
    parser.add_argument("--bayesian-state-file", default=None, help="persistent predictor state path; requires --workspace")


def _make_proxy(args: argparse.Namespace, *, port: int | None = None) -> OpenAIChatCompletionsProxy:
    protocol = getattr(args, "protocol", "auto")
    enabled_protocols = {
        "openai": {"openai"},
        "anthropic": {"anthropic"},
        "auto": {"openai", "anthropic"},
    }[protocol]
    return OpenAIChatCompletionsProxy(
        args.upstream,
        host=args.host,
        port=args.port if port is None else port,
        max_request_bytes=args.max_request_bytes,
        max_concurrent_requests=args.max_concurrent_requests,
        max_concurrent_prefetches=getattr(args, "max_concurrent_prefetches", 8),
        prefetch_ttl_ms=getattr(args, "prefetch_ttl_ms", 10_000),
        enabled_protocols=enabled_protocols,
        parallel_safe_tools=set(getattr(args, "parallel_safe_tool", [])),
        max_parallel_tools=getattr(args, "max_parallel_tools", 4),
        max_prefetch_branches=getattr(args, "max_prefetch_branches", 1),
        prefetch_compute_weight_ms_per_unit=getattr(args, "prefetch_compute_weight_ms_per_unit", 0.0),
        workspace_root=getattr(args, "workspace", None),
        bayesian_state_file=getattr(args, "bayesian_state_file", None),
    )


async def _serve(args: argparse.Namespace) -> int:
    proxy = _make_proxy(args)
    await proxy.start()
    print(
        f"spec-agent API proxy listening on {args.host}:{proxy.bound_port}",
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


async def _mcp_wrap(args: argparse.Namespace) -> int:
    command = list(args.command_args)
    if command and command[0] == "--":
        command.pop(0)
    if not command:
        raise ValueError("mcp-wrap requires a server command after --")
    return await run_mcp_wrap(
        command,
        workspace_root=args.workspace,
        state_file=args.state_file or os.environ.get("SPEC_AGENT_STATE_PATH"),
        max_message_bytes=args.max_message_bytes,
        max_pending_calls=args.max_pending_calls,
        summary=args.summary,
    )


async def _wrap(args: argparse.Namespace) -> int:
    child_command = list(args.command_args)
    if child_command and child_command[0] == "--":
        child_command.pop(0)
    if not child_command:
        raise ValueError("wrap requires a child command after --")
    if args.base_url_env is not None and not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", args.base_url_env):
        raise ValueError("base-url-env must be an environment variable name")
    if args.host not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("wrap supports loopback only")

    proxy = _make_proxy(args, port=0)
    await proxy.start()
    url_host = f"[{args.host}]" if ":" in args.host and not args.host.startswith("[") else args.host
    base_url = f"http://{url_host}:{proxy.bound_port}/v1"
    env = os.environ.copy()
    if proxy.bayesian_state_file is not None:
        env["SPEC_AGENT_STATE_PATH"] = str(proxy.bayesian_state_file)
    if args.protocol == "openai":
        env[args.base_url_env or "OPENAI_BASE_URL"] = base_url
    elif args.protocol == "anthropic":
        env[args.base_url_env or "ANTHROPIC_BASE_URL"] = base_url
    else:
        env["OPENAI_BASE_URL"] = base_url
        env["ANTHROPIC_BASE_URL"] = base_url
        if args.base_url_env:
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
        if args.summary:
            print(
                "spec-agent summary: "
                + json.dumps(proxy.coordinator.summary(), sort_keys=True, separators=(",", ":")),
                file=sys.stderr,
                flush=True,
            )


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "doctor":
            return run_doctor(args.workspace, args.protocol, json_output=args.json)
        if args.command == "serve":
            return asyncio.run(_serve(args))
        if args.command == "mcp-wrap":
            return asyncio.run(_mcp_wrap(args))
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
