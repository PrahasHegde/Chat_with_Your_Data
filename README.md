# <img src="frontend/public/favicon.svg" alt="" width="36" align="top"> Quillo

Ask questions about your own documents and get answers that point to the exact passage they came from. A React app on a FastAPI backend, with hybrid retrieval and streamed answers from Groq.

How it all works, every setting and how to change things: [developer guide](DEVELOPER_GUIDE.md).

## Features

- **Cited answers:** every claim links to its source passage, shown next to the original PDF page.
- **Hybrid search:** semantic (embeddings) and keyword (full-text) results are combined, so both paraphrases and exact terms such as part numbers are found. Small libraries are read in full.
- **Spreadsheets with real maths:** questions about CSV and Excel files are answered by running SQL over every row, shown as a chart or table with the query behind it.
- **Analytics:** a dashboard for every spreadsheet, with totals, trends, breakdowns, filters and insights written by the model.
- **Downloads:** save an answer as PDF, Word, Markdown or CSV, and a whole chat as Word.
- **Choice of models:** pick one for each question, all on Groq's free plan.
- **PDF, Word, Markdown and text files**, including scanned PDFs when [Tesseract](https://tesseract-ocr.github.io/) is installed.
- **Real streaming:** answers appear as they are generated, and can be stopped or regenerated.
- **Understands the question first:** a small model works out what to search for, resolves follow-ups like "what about the second one?", and searches English documents for questions in other languages. A request for a summary reads the whole document instead of a few passages.
- **Keeps answering at the limit:** when a model reaches its rate limit, another one steps in and the answer says so.
- **Suggested questions** after each answer.
- **Scoped chats:** limit a chat to the documents you choose.
- **Everything is saved:** documents, indexes and chats survive a restart. Search past chats by their content.
- Background indexing, drag and drop, light and dark themes. Works on phones and tablets, and can be added to the home screen.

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

Use Vercel if you would rather not run a server. Your own server has fewer limits.

### Vercel

1. Import this repository in Vercel. Leave the root directory and build settings as they are.
2. In the project, open **Storage** and connect a Postgres database, such as Neon. This sets `DATABASE_URL`. Documents, chats and the search index are all kept there.
3. Under **Settings > Environment Variables**, add:

   | Name | Value |
   | --- | --- |
   | `APP_PASSWORD` | the password for signing in, 10 characters or more |
   | `GROQ_API_KEY` | a key from [Groq](https://console.groq.com/keys) |

4. Redeploy. If a setting is missing, the page says which.

Choose a database region close to the function's region (`iad1`, Washington, unless you change it).

What is different there:

- Scanned PDFs can't be read, because Tesseract is not available. PDFs with text work.
- Files can be up to 25 MB; change this with `MAX_UPLOAD_MB`. Indexing has to finish within 5 minutes, which is enough for thousands of passages.
- The first visit after a quiet period can take 20 seconds or so, while Vercel installs the app's packages.
- Uploaded files count towards the size of your database.

### Your own server, with HTTPS

You need about 2 GB of memory and a disk that persists.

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
- `/api/health` as the health check, and exactly one instance, because indexing is queued in memory.

### Backups

With Docker, everything is in the `/data` volume. Stop the app before copying it, so the database is complete:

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
upload ─► parse (OCR if scanned) ─► chunk ─► embed ─► SQLite, or Postgres

spreadsheet ─► typed tables in DuckDB

question ─► plan the searches ─► semantic + keyword search ─► fuse ─┐
         └► if spreadsheets are in scope: LLM writes SQL ─► run it ──┴► LLM ─► stream with [n] citations
```

Generated SQL runs in a locked-down DuckDB connection: one `SELECT`, read-only copies, no file or network access, and limits on time and memory.

```
backend/app/
  api/           HTTP routes
  services/
    parsers.py       file formats
    documents.py     upload, background indexing, deletion
    planning.py      what to search for
    chunking.py      splitting documents into passages
    retrieval.py     hybrid search
    tables.py        spreadsheet import and sandboxed queries
    storage.py       uploaded files, on disk or in Postgres
    llm.py           model provider
    chat.py          conversations, prompts, answering
    analytics.py     dashboards and insights
    export.py        Word and Markdown downloads
  auth.py        sign-in
  middleware.py  request checks and security headers
  config.py      every setting
  db.py          tables and full-text index
backend/vercel_app.py  entry point on Vercel, imported by index.py
frontend/src/
  api/           typed client and queries
  components/    shared UI
  features/      analytics, chat, data (charts and tables), library, session, sources
deploy/          HTTPS setup for a public server, and the Vercel build
```

### Extending it

| To | Do this |
| --- | --- |
| Support a file type | Add a function with `@parser(".ext")` in `services/parsers.py`. The UI picks it up. |
| Use other Groq models | Set `LLM_MODELS`. The first is the default; the last prepares the searches. The others stand in when one is at its limit. |
| Use another LLM provider | Install its LangChain package, then set `LLM_PROVIDER`, `LLM_MODELS` and its API key. |
| Change the embedding model | Set `EMBEDDING_MODEL` to a mean-pooling model that publishes `onnx/model.onnx`. Documents are re-indexed on the next start; on Vercel, use the retry button. |
| Use Postgres on your own server | Set `DATABASE_URL`. |
| Change Python packages | Edit `backend/requirements.txt` and `constraints.txt`, then run `deploy/vercel-requirements.sh`. |
| Change the look | Edit the colour variables at the top of `frontend/src/index.css`. |

## Limits

- It is built for one person or a small team who share a library. Outside Vercel, run a single instance.
- Passages relevant to a question are sent to the LLM provider. For spreadsheets that means column names, example values and query results. Parsing, OCR, embedding, search and SQL run locally.
- A calculation is exact, but the model chooses what to calculate. Open "How this was calculated" before relying on a figure.
- For large libraries, the model sees the most relevant passages, not everything, so "summarise all of it" works best on a small scope.
- Tables are added through `create_all`. Add a migration tool such as Alembic before changing the schema of data you want to keep.

## License

MIT

## Author

Prahas Hegde, AI developer: [LinkedIn](https://www.linkedin.com/in/prahaas-baburai-hegdae-4a2464255/) | [GitHub](https://github.com/PrahasHegde)
