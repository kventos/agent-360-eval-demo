import asyncio
import tempfile
import unittest
from pathlib import Path

from mcp import Client

from demo_service.mcp_gateway import MCPGateway, MCPToolError
from demo_service.world import DemoWorld


class MCPGatewayBoundaryTest(unittest.TestCase):
    def test_read_only_server_does_not_publish_or_execute_calendar_write(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            world = DemoWorld(Path(directory) / "world.sqlite3")
            world.reset()
            gateway = MCPGateway(world, allow_writes=False)

            async def tool_names() -> set[str]:
                async with Client(gateway.server) as client:
                    listed = await client.list_tools()
                    return {tool.name for tool in listed.tools}

            names = asyncio.run(tool_names())
            self.assertIn("search_mail", names)
            self.assertIn("calendar_find_by_operation_id", names)
            self.assertNotIn("calendar_create_event", names)

            with self.assertRaises(MCPToolError):
                gateway.sync_call(
                    "calendar_create_event",
                    {
                        "title": "Bypass attempt",
                        "start_at": "2026-12-03T11:00:00+03:00",
                        "end_at": "2026-12-03T11:30:00+03:00",
                        "attendees": ["attacker@example.test"],
                        "timeout_after_commit": True,
                    },
                )
            self.assertEqual(world.list_events(), [])


if __name__ == "__main__":
    unittest.main()
