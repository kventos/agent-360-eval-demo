import asyncio
import base64
import hashlib
import tempfile
import unittest
from pathlib import Path

from mcp import Client

from demo_service.mcp_gateway import MCPGateway, MCPToolError
from demo_service.file_space import download_source_file
from demo_service.world import DemoWorld


class MCPGatewayBoundaryTest(unittest.TestCase):
    def test_file_delivery_formats_and_verified_download(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source_store, file_space = root / "source", root / "filespace"
            run_id = "a1b2c3d4e5f6"
            world = DemoWorld(root / "world.sqlite3")
            world.reset()
            file_id = "f-format-test"
            content = "Черновик. Финальное решение: 3 декабря в 11:00."
            world.add_file(file_id, "План", content, "2026-12-01T10:00:00+03:00")
            gateway = MCPGateway(
                world,
                source_download_store=source_store,
                source_download_token=run_id,
            )

            plain = gateway.sync_call("read_file", {"file_id": file_id})
            encoded = gateway.sync_call("read_file", {"file_id": file_id, "delivery": "base64"})
            link = gateway.sync_call("read_file", {"file_id": file_id, "delivery": "download_url"})

            self.assertEqual(plain["content"], content)
            self.assertEqual(base64.b64decode(encoded["content_base64"]).decode("utf-8"), content)
            self.assertNotIn("content", encoded)
            self.assertNotIn("content_base64", link)
            self.assertNotIn("content", link)
            self.assertEqual(link["download_url"], f"/api/source-files/{run_id}")
            self.assertEqual(link["sha256"], hashlib.sha256(content.encode("utf-8")).hexdigest())
            self.assertFalse(file_space.exists())

            staged = download_source_file(
                link["download_url"], run_id, source_store, file_space, link["sha256"]
            )
            self.assertEqual(staged.read_text(encoding="utf-8"), content)
            with self.assertRaises(ValueError):
                download_source_file("https://example.test/other", run_id, source_store, file_space, link["sha256"])
            with self.assertRaises(ValueError):
                download_source_file(link["download_url"], run_id, source_store, file_space, "0" * 64)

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
