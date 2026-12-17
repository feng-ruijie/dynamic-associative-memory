"""Local client entry points. One UTF-8 JSON line per request and response."""
from __future__ import annotations

from argparse import ArgumentParser
from dataclasses import asdict
import json
import sys

from . import AgentMemory, VERSION


def dispatch(memory, msg):
    op = msg["op"]
    if op == "append":
        return {"inserted": memory.record_batch(msg["events"])}
    if op == "suggest":
        return memory.suggest(msg["request"]).to_dict()
    if op == "compare":
        return {k: p.to_dict() for k, p in memory.compare(msg["request"]).items()}
    if op == "recall":
        return memory.recall(**msg["request"])
    if op == "companions":
        return asdict(memory.companions(**msg["request"]))
    raise ValueError("Unknown operation")


def stream(memory, source, sink):
    for line in source:
        try:
            msg = json.loads(line)
            if not isinstance(msg, dict):
                raise ValueError("Expected an object")
            result = {"ok": True, "result": dispatch(memory, msg)}
        except (ValueError, KeyError, TypeError, OverflowError) as error:
            result = {"ok": False, "error": str(error)}
        print(json.dumps(result, ensure_ascii=False, allow_nan=False), file=sink, flush=True)


def main():
    parser = ArgumentParser(prog="agentos-memory")
    parser.add_argument("--version", action="version", version=VERSION)
    commands = parser.add_subparsers(dest="cmd", required=True)
    demo = commands.add_parser("demo", help="Inspect four examples via a local web app")
    demo.add_argument("--port", type=int, default=8765)
    demo.add_argument("--open", action="store_true", help="Open in your browser")
    io = commands.add_parser("stdio", help="JSON lines for one trusted local host")
    io.add_argument("--db", required=True, help="SQLite file path, or :memory:")
    io.add_argument("--owner", required=True)
    io.add_argument("--offset", type=int, default=0, help="Fixed UTC offset in minutes")
    args = parser.parse_args()
    if args.cmd == "demo":
        from .demo import run
        run(args.port, launch=args.open)
    elif args.cmd == "stdio":
        for handle in (sys.stdin, sys.stdout):
            handle.reconfigure(encoding="utf-8")
        with AgentMemory(args.db, args.owner, offset_minutes=args.offset) as memory:
            stream(memory, sys.stdin, sys.stdout)


if __name__ == "__main__":
    main()
