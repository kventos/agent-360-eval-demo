"""Run the read-only synthetic 360 MCP server over Streamable HTTP."""

from __future__ import annotations

import argparse
from pathlib import Path

from .mcp_gateway import MCPGateway
from .world import DemoWorld


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path("demo.sqlite3"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    args = parser.parse_args()

    world = DemoWorld(args.db)
    if not world.search_mail(""):
        world.reset()
    gateway = MCPGateway(world, allow_writes=False)
    gateway.server.run(
        transport="streamable-http",
        host=args.host,
        port=args.port,
        streamable_http_path="/mcp",
        json_response=True,
        stateless_http=True,
    )


if __name__ == "__main__":
    main()
