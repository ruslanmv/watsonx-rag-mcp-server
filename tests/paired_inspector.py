"""Private paired runner for the optional Python 3.12 fixture job."""

import asyncio
import json
import os
import shutil
import socket
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn

# MatrixLab owns the stdio session. Inspector connects only to our local MCP app.
STDIO = """
import { createMcpServer } from './dist/server.js'
import { StdioServerTransport } from '@modelcontextprotocol/sdk/server/stdio.js'
await createMcpServer().connect(new StdioServerTransport())
"""


@asynccontextmanager
async def inspect_locally(app, path, temp):
    from app.mcp_sandbox import Session, _initialize_and_list_tools, _rpc

    inspector = Path(os.environ["MATRIX_INSPECTOR_ROOT"]).resolve(strict=True)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{sock.getsockname()[1]}{path}"
        server = uvicorn.Server(uvicorn.Config(app, access_log=False, log_level="error", ws="none"))
        worker = asyncio.create_task(server.serve(sockets=[sock]))
        try:
            async with asyncio.timeout(10):
                while not server.started:
                    if worker.done():
                        await worker
                        raise RuntimeError("fixture failed to start")
                    await asyncio.sleep(0.01)
            node = shutil.which("node")
            if not node:
                raise RuntimeError("node required")
            env = dict(NODE_ENV="test", LOG_LEVEL="silent", INSPECTOR_ALLOWED_TARGETS=url,
                       INSPECTOR_TIMEOUT_MS="3000", HOME=str(temp))
            proc = await asyncio.create_subprocess_exec(
                node, "--input-type=module", "-e", STDIO, cwd=inspector, env=env,
                stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            )
            try:
                session = Session("one", "fixture", temp, "local", None, process=proc)
                await _initialize_and_list_tools(session)
                names = {t["name"] for t in session.tools}
                assert {"inspector.list_capabilities", "inspector.invoke_tool_test"} <= names

                async def ask(method, **params):
                    response = await _rpc(session, "tools/call", {
                        "name": "inspector." + method, "arguments": {"targetUrl": url, **params},
                    })
                    result = response["result"]
                    if result.get("isError") or len(result["content"]) != 1:
                        raise ValueError("Inspector rejected fixture")
                    return json.loads(result["content"][0]["text"])

                yield ask
            finally:
                if proc.returncode is None:
                    proc.kill()
                await proc.wait()
        finally:
            server.should_exit = True
            await asyncio.wait_for(worker, 8)
