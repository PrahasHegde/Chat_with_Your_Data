# <img src="frontend/public/favicon.svg" alt="" width="36" align="top"> Quillo

Ask questions about your own documents and get answers that point to the exact passage they came from. A React app on a FastAPI backend, with hybrid retrieval and streamed answers from Groq.

## Features

- **Cited answers:** every claim links to its source passage, shown next to the original PDF page.
- **Hybrid search:** semantic (FAISS) and keyword (SQLite FTS5) results are combined, so both paraphrases and exact terms such as part numbers are found. Small libraries are read in full.
- **Spreadsheets with real maths:** questions about CSV and Excel files are answered by running SQL over every row, shown as a chart or table with the query behind it.
- **PDF, Word, Markdown and text files**, including scanned PDFs when [Tesseract](https://tesseract-ocr.github.io/) is installed.
- **Real streaming:** answers appear as they are generated, and can be stopped or regenerated.
- **Follow-up questions:** "what about the second one?" is rewritten into a full search query.
- **Scoped chats:** limit a chat to the documents you choose.
- **Everything is saved:** documents, indexes and chats survive a restart. Search past chats, or export one as Markdown.
- Background indexing, drag and drop, light and dark themes, mobile layout.

## Run it

You need Python 3.11+, Node 22.12+ and a [Groq API key](https://console.groq.com/keys).

```bash
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r backend/requirements.txt -c backend/constraints.txt
npm --prefix frontend install
npm --prefix frontend run build
```

Copy `.env.example` to `.env` and add your key. Then:

```bash
cd backend
python -m app
```

Open http://localhost:8010. The first start downloads the embedding model (about 90 MB).

### With Docker

Set `GROQ_API_KEY` and `APP_PASSWORD` in `.env`, then:

```bash
docker compose up --build
```

## Deploy

The app needs a server with about 2 GB of memory and a disk that persists.

### Your own server, with HTTPS

1. Point a domain at the server and open ports 80 and 443.
2. Install Docker, clone this repository, and create `.env` with `GROQ_API_KEY`, `APP_PASSWORD` and `DOMAIN`.
3. Start it:

   ```bash
   docker compose -f compose.yaml -f deploy/compose.prod.yaml up --build -d
   ```

Caddy obtains the certificate by itself. To update, run `git pull` and the same command again.

### A hosting platform

Any platform that builds a `Dockerfile` works. Give it:

- a persistent disk mounted at `/data`, writable by the container's `app` user,
- `GROQ_API_KEY`, `APP_PASSWORD`, and `ALLOWED_HOSTS` set to the public host name,
- `FORWARDED_ALLOW_IPS=*`, so the app knows it is behind the platform's HTTPS proxy,
- `/api/health` as the health check, and exactly one instance: the index lives in memory.

### Backups

Everything is in the `/data` volume. Stop the app before copying it, so the database is complete:

```bash
docker compose stop app
docker compose cp app:/data ./backup
docker compose start app
```

### Security

- Everyone signs in with the same password and shares one library. There are no separate accounts.
- The app refuses to listen beyond its own machine without a password. Password guesses are limited, and changing the password signs everyone out.
- Sessions use signed, HTTP-only cookies. Requests from other sites and unknown host names are refused, and a content security policy is set.

## Develop

Run the API and the UI separately, with live reload:

```bash
cd backend && uvicorn app.main:create_app --factory --reload --port 8010
cd frontend && npm run dev        # http://localhost:5173
```

Checks:

```bash
pip install -r backend/requirements-dev.txt -c backend/constraints.txt
cd backend && pytest && ruff check . && ruff format --check .
cd frontend && npm test && npm run build
```

API documentation is at http://localhost:8010/api/docs.

## How it works

```
upload ─► parse (OCR if scanned) ─► chunk ─► embed ─► SQLite ─► FAISS, in memory

spreadsheet ─► typed tables in DuckDB

question ─► rewrite if follow-up ─► semantic + keyword search ─► fuse ─┐
         └► if spreadsheets are in scope: LLM writes SQL ─► run it ──┴► LLM ─► stream with [n] citations
```

Generated SQL runs in a locked-down DuckDB connection: one `SELECT`, read-only copies, no file or network access, and limits on time and memory.

```
backend/app/
  api/           HTTP routes
  services/
    parsers.py       file formats
    documents.py     upload, background indexing, deletion
    retrieval.py     hybrid search
    tables.py        spreadsheet import and sandboxed queries
    llm.py           model provider
    chat.py          conversations, prompts, answering
  auth.py        sign-in
  middleware.py  request checks and security headers
  config.py      every setting
  db.py          tables and full-text index
frontend/src/
  api/           typed client and queries
  components/    shared UI
  features/      chat, data (charts and tables), library, session, sources
deploy/          HTTPS setup for a public server
```

### Extending it

| To | Do this |
| --- | --- |
| Support a file type | Add a function with `@parser(".ext")` in `services/parsers.py`. The UI picks it up. |
| Use other Groq models | Set `LLM_MODELS`. The first is the default; the last also rewrites follow-ups. |
| Use another LLM provider | Install its LangChain package, then set `LLM_PROVIDER`, `LLM_MODELS` and its API key. |
| Change the embedding model | Set `EMBEDDING_MODEL`. Documents are re-indexed on the next start. |
| Change the look | Edit the colour variables at the top of `frontend/src/index.css`. |

## Limits

- It is built for one person or a small team who share a library, running as a single instance.
- Passages relevant to a question are sent to the LLM provider. For spreadsheets that means column names, example values and query results. Parsing, OCR, embedding, search and SQL run locally.
- A calculation is exact, but the model chooses what to calculate. Open "How this was calculated" before relying on a figure.
- For large libraries, the model sees the most relevant passages, not everything, so "summarise all of it" works best on a small scope.
- Tables are added through `create_all`. Add a migration tool such as Alembic before changing the schema of data you want to keep.

## License

MIT

## Author

Prahas Hegde, AI developer: [LinkedIn](https://www.linkedin.com/in/prahaas-baburai-hegdae-4a2464255/) | [GitHub](https://github.com/PrahasHegde)
