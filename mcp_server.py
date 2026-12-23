"""подключает память к Claude Code, Codex, Cursor и всему, что умеет MCP"""
import contextlib
import sys

from mcp.server.mcpserver import MCPServer

import mem

server = MCPServer("mem-rag")


@server.tool()
def search_memory(query: str, k: int = 5) -> str:
    """Ищет в заметках, решениях и чатах пользователя. Зови перед ответом про прошлое и договорённости.
    Куски с пометкой «заменено» устарели: опирайся на новые."""
    cfg = mem.load_config()
    # stdout занят протоколом, любой лишний print его ломает
    with contextlib.redirect_stdout(sys.stderr):
        try:
            mem.index(cfg, limit=30)
        except OSError as e:
            print(f"индекс не обновился: {e}")
        found = mem.search(cfg, query, max(1, min(k, 20)))
    return "\n".join(map(mem.show, found)) or "ничего не нашёл"


if __name__ == "__main__":
    server.run()
