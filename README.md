# JobFit AI

An AI job-application assistant. Paste a job description and it:

1. **Scores your fit (0–100)** using **RAG** over your resume — it embeds your
   resume into a vector index, retrieves the best-matching experience for each
   requirement in the JD, and aggregates the similarities.
2. **Writes an honest gap analysis** — the requirements with no supporting
   evidence, and how to address each (no fabricated experience).
3. **Drafts a tailored application note** using **Claude**, grounded only in the
   evidence the RAG step found.

It's also exposed as an **MCP server**, so any MCP client (e.g. Claude Desktop)
can call `score_fit`, `gap_analysis`, and `draft_application` as tools.

> Design choice: JobFit **assists**, it does not auto-submit applications or
> scrape job boards. The human stays in the loop — which keeps it within every
> platform's terms of service and makes it a cleaner engineering showcase.

![JobFit AI demo](docs/demo.png)

## Architecture

```
          Job Description
                 │
                 ▼
   ┌──────────────────────────┐      resume.md
   │  RAG Fit-Matcher         │◀───── chunk + embed (vector index)
   │  (matcher.py)            │
   │  • extract requirements  │
   │  • retrieve evidence     │──► FitReport { score, matched[], gaps[] }
   └──────────────────────────┘
                 │
                 ▼
   ┌──────────────────────────┐
   │  Claude Agent            │  system + grounded prompt
   │  (agent.py)              │  → Pitch · Gap Analysis · Draft Note
   └──────────────────────────┘
                 │
      ┌──────────┴───────────┐
      ▼                      ▼
  FastAPI + Web UI      MCP Server
  (api.py, web/)        (mcp_server.py)
```

**Stack:** Python, FastAPI, Claude (Anthropic SDK), RAG (embeddings + cosine
vector index), Model Context Protocol, scikit-learn, vanilla-JS UI.

Embeddings use `sentence-transformers` (all-MiniLM-L6-v2) when installed, and
fall back to a TF-IDF vectorizer so the project runs with **zero model
downloads**. The in-memory cosine index is a drop-in point for Chroma / FAISS /
pgvector.

## Quickstart

```bash
python3 -m venv .venv && source .venv/bin/activate   # Python 3.10+
pip install -r requirements.txt
cp .env.example .env          # optional: only needed for Claude-written output
uvicorn jobfit.api:app --reload
# open http://127.0.0.1:8000
```

**No API key needed.** Without one, everything runs locally and for free: the
fit score, RAG evidence, gaps, and a pitch, gap analysis and draft note from the
built-in writer (`jobfit/writer.py`). It rewrites your real resume bullets in
first person, names the skills that matched, scales its claims to the score, and
suggests your closest related experience for each gap. It never invents
experience. Add `ANTHROPIC_API_KEY` to have Claude write them instead.

### Use it as an MCP server

```bash
python -m jobfit.mcp_server      # stdio transport
```

Add to an MCP client config, e.g. Claude Desktop:

```json
{
  "mcpServers": {
    "jobfit": { "command": "python", "args": ["-m", "jobfit.mcp_server"] }
  }
}
```

### API

`POST /analyze  {"job_description": "..."}` → fit score, pitch, gap analysis,
draft note, matched evidence, and gaps.

## Make it yours

Replace `data/resume.md` with your own resume (markdown, one bullet per line).
That's the only file you need to edit.

## Tests

```bash
pytest -q
```

## License

MIT
