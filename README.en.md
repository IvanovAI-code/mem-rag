# mem-rag

**Memory for an AI agent, so it doesn't reread the whole history every time.**

[Русский](README.md)

Notes, decisions and chats stay in plain Markdown files. The agent asks a question and gets a few relevant chunks. My own base is 43k chunks (20M characters); an average answer is about 2.4k characters.

## Run

Needs Python 3.11+ and [Ollama](https://ollama.com).

```bash
ollama pull bge-m3
pip install -r requirements.txt
python mem.py index
python mem.py "во сколько мы открываемся"   # "when do we open"
```

It works out of the box on a demo base (a fictional coffee shop, in Russian). Set your own folders in [mem.toml](mem.toml).

```bash
claude mcp add mem-rag -- python /full/path/mcp_server.py
```

## How it works

- keyword search (SQLite FTS5) and semantic search (bge-m3), merged by rank
- only changed chunks are embedded again
- `status: replaced` pushes outdated decisions down and marks them
- search runs locally; the agent you connect does see the chunks it gets

On 12 demo questions where a decision had changed, the current one came first 1 time without the status mark and 7 times with it. The questions are few and I wrote them myself, so treat this as a sanity check, not a benchmark. Full table: [README.md](README.md#замеры).

Limits: single user, brute-force search, and it doesn't decide by itself what to remember.

Built together with Claude Code. [MIT](LICENSE).
