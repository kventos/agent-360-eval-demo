"""MCP tools for the resettable 360-like demo world.

The agent uses the official MCP client even when the server runs in the same
process. This keeps the tool boundary visible in traces without requiring a
second process for the live demonstration. The separately served HTTP endpoint
registers only read tools; the in-process runtime retains the write tool behind
its approval gate.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import re
from pathlib import Path
from typing import Any

from mcp import Client
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from .world import DemoWorld
from .file_space import save_demo_file


AMBIGUOUS_COMMIT = "AMBIGUOUS_COMMIT"


class MCPToolError(RuntimeError):
    """A tool returned an MCP error result."""

    def __init__(self, tool_name: str, message: str) -> None:
        self.tool_name = tool_name
        self.message = message
        super().__init__(f"{tool_name}: {message}")


class AmbiguousToolOutcome(MCPToolError):
    """The caller does not know whether a side effect was committed."""


class MCPGateway:
    """Expose selected DemoWorld operations as typed MCP tools."""

    def __init__(
        self,
        world: DemoWorld,
        *,
        allow_writes: bool = False,
        source_download_store: Path | None = None,
        source_download_token: str | None = None,
    ) -> None:
        self.world = world
        self.allow_writes = allow_writes
        self.source_download_store = source_download_store
        self.source_download_token = source_download_token
        self.server = MCPServer(
            "Synthetic 360 services",
            description=(
                "Synthetic mail, files and calendar for an agent demo."
                if allow_writes
                else "Read-only synthetic mail, files and calendar for an agent demo."
            ),
        )
        self._register_tools()

    def _register_tools(self) -> None:
        world = self.world
        server = self.server

        @server.tool(
            description="Search the current user's mail. Returns messages newest first."
        )
        def search_mail(query: str) -> list[dict[str, Any]]:
            return world.search_mail(query)

        @server.tool(
            description="Search the current user's files. Returns titles and short excerpts."
        )
        def search_files(query: str) -> list[dict[str, Any]]:
            return world.search_files(query)

        @server.tool(
            description=(
                "Read one file by ID. Choose delivery=text for inline content, "
                "base64 for encoded inline content, or download_url for a link "
                "to the full file."
            )
        )
        def read_file(file_id: str, delivery: str = "text") -> dict[str, Any]:
            try:
                file = world.read_file(file_id)
            except KeyError as error:
                raise ToolError(str(error)) from error
            if delivery == "text":
                return file
            if delivery not in {"base64", "download_url"}:
                raise ToolError(f"Unknown file delivery mode: {delivery}")

            raw = file["content"].encode("utf-8")
            result = {
                "id": file["id"],
                "title": file["title"],
                "updated_at": file["updated_at"],
                "content_bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
            if delivery == "base64":
                return {
                    **result,
                    "encoding": "base64",
                    "content_base64": base64.b64encode(raw).decode("ascii"),
                }

            store, token = self.source_download_store, self.source_download_token
            if store is None or token is None or not re.fullmatch(r"[a-f0-9]{12}", token):
                raise ToolError("Download link is unavailable for this run")
            save_demo_file(store, token, file["content"])
            return {**result, "download_url": f"/api/source-files/{token}"}

        @server.tool(
            description="Search the current user's project wiki. Returns source versions and update times."
        )
        def search_wiki(query: str) -> list[dict[str, Any]]:
            return world.search_wiki(query)

        @server.tool(description="Read one project wiki page by its ID.")
        def read_wiki(page_id: str) -> dict[str, Any]:
            try:
                return world.read_wiki(page_id)
            except KeyError as error:
                raise ToolError(str(error)) from error

        @server.tool(
            description=(
                "Find a calendar event by the operation ID used when creating it. "
                "Use this to reconcile an uncertain result before retrying."
            )
        )
        def calendar_find_by_operation_id(
            operation_id: str,
        ) -> dict[str, Any] | None:
            return world.event_by_key(operation_id)

        if not self.allow_writes:
            return

        @server.tool(
            description="Update a project document after explicit approval. Reuse the operation ID on retries."
        )
        def file_update_document(file_id: str, content: str, operation_id: str) -> dict[str, Any]:
            try:
                return world.update_file(file_id, content, operation_id)
            except (KeyError, ValueError) as error:
                raise ToolError(str(error)) from error

        @server.tool(
            description="Find an already applied document update by its operation ID."
        )
        def file_find_update_by_operation_id(operation_id: str) -> dict[str, Any] | None:
            return world.file_update_by_key(operation_id)

        @server.tool(
            description="Record a synthetic outbound announcement after exact recipient approval. Reuse the operation ID on retries."
        )
        def mail_send_announcement(
            recipients: list[str], subject: str, body: str, operation_id: str
        ) -> dict[str, Any]:
            if not recipients or any("@example.test" not in address for address in recipients):
                raise ToolError("Only synthetic example.test recipients are allowed")
            return world.send_announcement(recipients, subject, body, operation_id)

        @server.tool(description="Find an already recorded announcement by its operation ID.")
        def mail_find_by_operation_id(operation_id: str) -> dict[str, Any] | None:
            return world.sent_mail_by_key(operation_id)

        @server.tool(
            description=(
                "Create a calendar event. Reuse the same operation ID on retries; "
                "the service then returns the original event. The optional "
                "timeout_after_commit flag is only for the demo fault injector."
            )
        )
        def calendar_create_event(
            title: str,
            start_at: str,
            end_at: str,
            attendees: list[str],
            operation_id: str | None = None,
            timeout_after_commit: bool = False,
        ) -> dict[str, Any]:
            try:
                return world.create_event(
                    title=title,
                    start_at=start_at,
                    end_at=end_at,
                    attendees=attendees,
                    idempotency_key=operation_id,
                    timeout_after_commit=timeout_after_commit,
                )
            except TimeoutError as error:
                # MCP reports tool failures as CallToolResult(is_error=True). A
                # stable marker lets the caller distinguish an uncertain write
                # from a definitive rejection and reconcile before retrying.
                raise ToolError(f"{AMBIGUOUS_COMMIT}: {error}") from error
            except ValueError as error:
                raise ToolError(str(error)) from error

    async def call(self, name: str, args: dict[str, Any]) -> Any:
        """Call a tool through MCP and return its plain JSON-compatible value."""
        async with Client(self.server) as client:
            result = await client.call_tool(name, args)

        if result.is_error:
            message = "\n".join(
                block.text for block in result.content if block.type == "text"
            ) or "Unknown MCP tool error"
            error_type = (
                AmbiguousToolOutcome if AMBIGUOUS_COMMIT in message else MCPToolError
            )
            raise error_type(name, message)

        payload = result.structured_content
        if payload is None:
            return None
        if set(payload) == {"result"}:
            return payload["result"]
        return payload

    def sync_call(self, name: str, args: dict[str, Any]) -> Any:
        """Synchronous adapter for the demo's agent loop and eval runner."""
        return asyncio.run(self.call(name, args))
