# Quillo developer guide

How Quillo works, how to run and change it, and what to check when something goes wrong. For a short introduction and deployment steps, read the [README](README.md).

**Contents**

1. [What it does](#1-what-it-does)
2. [Getting started](#2-getting-started)
3. [The big picture](#3-the-big-picture)
4. [What happens to a document](#4-what-happens-to-a-document)
5. [What happens to a question](#5-what-happens-to-a-question)
6. [Models and limits](#6-models-and-limits)
7. [Analytics](#7-analytics)
8. [Downloads](#8-downloads)
9. [Data and storage](#9-data-and-storage)
10. [API](#10-api)
11. [Frontend](#11-frontend)
12. [Settings](#12-settings)
13. [Tests and checks](#13-tests-and-checks)
14. [Deployment](#14-deployment)
15. [Security](#15-security)
16. [How to change things](#16-how-to-change-things)
17. [Troubleshooting](#17-troubleshooting)
18. [Known limits](#18-known-limits)

## 1. What it does

People upload documents and ask questions about them. Every claim in an answer links to the passage it came from.

| Area | What the user gets |
| --- | --- |
| Library | Upload PDF, Word (`.docx`), Markdown, text, CSV and Excel (`.xlsx`) files |
| Chat | Streamed, cited answers, suggested next questions, stop, answer again, choice of model |
| Scope | A chat can be limited to chosen documents |
| Calculations | Questions about spreadsheets are answered by running SQL over every row, with a chart or table |
| Analytics | A dashboard for each spreadsheet, with filters and a written summary from the model |
| Downloads | Answers as PDF, Word, Markdown or CSV; whole chats as Word |
| Devices | Desktop, tablet and phone; can be added to the home screen; light and dark themes |

## 2. Getting started

You need Python 3.11 or newer, Node 22.12 or newer, and a [Groq API key](https://console.groq.com/keys).

```bash
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r backend/requirements-dev.txt -c backend/constraints.txt
npm --prefix frontend install
npm --prefix frontend run build
```

Copy `.env.example` to `.env` and set `GROQ_API_KEY`. Then start it:

```bash
cd backend
python -m app                     # http://localhost:8010
```

The first start downloads the embedding model (about 90 MB).

While developing, run both parts with live reload, in two terminals:

```bash
cd backend && uvicorn app.main:create_app --factory --reload --port 8010
cd frontend && npm run dev        # http://localhost:5173, passes /api on to port 8010
```

`python -m app` serves the built UI from `frontend/dist`. After changing the frontend, run `npm run build` again to see the change on port 8010.

## 3. The big picture

```
Browser (React)
   │  JSON and server-sent events, all under /api
FastAPI
   ├── api/         routes: check the input, call a service
   ├── services/    all the logic
   └── db.py        SQLite on your machine, Postgres on Vercel
         │
         ├── embedding model: runs locally (ONNX), no outside service
         ├── DuckDB: one small database file per spreadsheet
         └── Groq: the only outside service the running app sends text to
```

| Part | Technology |
| --- | --- |
| API | FastAPI, Pydantic, Uvicorn |
| Database | SQLAlchemy with SQLite (full-text search: FTS5) or Postgres (full-text search: GIN index) |
| Embeddings | `all-MiniLM-L6-v2` on ONNX Runtime, searched with NumPy |
| Language models | Groq, through LangChain's `init_chat_model` |
| Spreadsheets | DuckDB, with pandas and openpyxl to read Excel |
| UI | React 19, TypeScript, Vite, Tailwind CSS 4, TanStack Query, React Router |

`create_app` in `backend/app/main.py` builds every service and connects them. Read it first.

```
backend/
  app/
    main.py              builds the app, serves the UI
    __main__.py          `python -m app`
    config.py            every setting
    db.py                tables and full-text index
    auth.py              sign-in with the shared password
    middleware.py        request checks and security headers
    errors.py            errors that are safe to show to users
    schemas.py           request and response shapes
    api/                 routes: session, documents, analytics, conversations
    services/
      documents.py       upload, background indexing, deletion
      parsers.py         file formats, OCR
      chunking.py        splitting text into passages
      embeddings.py      text to vectors
      vector_index.py    vectors in memory
      planning.py        what a question needs
      retrieval.py       finding passages
      tables.py          spreadsheet import, sandboxed SQL
      chat.py            conversations, prompts, answering
      llm.py             models, limits, switching
      analytics.py       dashboards and insights
      export.py          Word and Markdown files
      storage.py         files on disk or in Postgres
  tests/
  vercel_app.py          entry point on Vercel
frontend/src/
  api/                   typed client, queries, event stream reader
  components/            shared UI and browser helpers
  features/              analytics, chat, data, library, session, sources
  index.css              colours, text styles, print styles
deploy/                  HTTPS setup, Vercel build scripts
index.py                 imports backend/vercel_app.py for Vercel
requirements.txt         for Vercel only, generated: do not edit
```

## 4. What happens to a document

`DocumentService` in `documents.py` runs these steps:

1. **Store.** The file is saved while its SHA-256 hash is computed. Uploading the same content twice returns the document that is already there.
2. **Queue.** The status goes `queued` → `processing` → `ready`, or `failed` with a message for the user. One worker thread indexes one document at a time. On Vercel, the upload request does the work after it has sent its response.
3. **Parse.** `parsers.py` returns pages of text. A PDF page with fewer than 20 characters counts as a scan and goes through OCR, if Tesseract is installed. Spreadsheets become tables in a DuckDB file, and only a description of each table is indexed as text.
4. **Split.** `chunking.py` makes passages of up to 1,000 characters. Text with headings is split by section, and each passage starts with its heading path, such as `Leave › Porto`.
5. **Embed.** Each passage, with the document's name in front, becomes a vector.
6. **Save.** Passages and vectors go into `chunks`. The full-text index follows by itself.

**Re-indexing.** Each document records the embedding model and `chunking.VERSION` it was indexed with. If either changes, documents are indexed again: at the next start on your own machine, or one at a time when the document list is opened on Vercel. Raise `VERSION` whenever you change how passages are built.

## 5. What happens to a question

`ChatService.answer` in `chat.py` controls the flow.

```
question
  ├─ 1. plan        small model: kind, searches, documents, spreadsheets?
  ├─ 2. calculate   only if needed: model writes SQL, DuckDB runs it
  ├─ 3. search      semantic + keyword, combined and widened
  ├─ 4. answer      chosen model, streamed, with [n] citations
  └─ 5. save        answer with a copy of its sources
```

**1. Plan** (`planning.py`). The last model in `LLM_MODELS` replies with JSON:

- `kind`: `lookup` (find passages), `overview` (read whole documents) or `chat` (greetings and the like, no search).
- `searches`: up to four searches, with words like "it" resolved from the conversation, in the language of the documents.
- `documents`: which documents the user means.
- `spreadsheets`: whether figures could help.

If the reply is unusable, the question itself becomes the search.

**2. Calculate** (`tables.py`). The chosen model sees the table descriptions and writes one `SELECT`, or `NONE`. If the query fails, it gets the error and one more try. The result becomes source 1.

**3. Search** (`retrieval.py`).

- If everything in scope is at most 16,000 characters, all of it is used and nothing is searched.
- Otherwise each search runs twice: by meaning (vectors) and by words (full text). The two rankings are combined with reciprocal rank fusion.
- The rankings of the different searches then take turns, so every part of the question gets its best passages.
- The best six are widened with the passages before and after them, until about 11,000 characters are reached. With a calculation, a quarter of that is used.
- An `overview` reads whole documents or, if they are too long, the start of each passage.

**4. Answer.** `ANSWER_PROMPT` holds the rules on accuracy, citations and layout. The model ends with a `<next>` block of suggested questions, which `AnswerText` removes from the visible text.

**5. Save.** The answer is stored with a copy of its sources, so citations still work after a document is deleted. If the user stops an answer or leaves, what was written so far is kept. "Answer again" replaces the old answer only once there is a new one.

### Where the prompts are

| Prompt | File | Purpose |
| --- | --- | --- |
| `PROMPT` | `planning.py` | Understand the question |
| `PLAN_PROMPT` | `chat.py` | Write SQL |
| `ANSWER_PROMPT` | `chat.py` | Write the answer |
| `CHAT_PROMPT` | `chat.py` | Greetings and small talk |
| `INSIGHTS_PROMPT` | `analytics.py` | Comment on a dashboard |

After changing a prompt, ask a fixed set of questions you know the answers to, and compare. The automated tests use a stand-in model, so they cannot tell you whether answers got better.

## 6. Models and limits

`LLM_MODELS` is a list, and the order matters:

- The **first** model is the default.
- The **last** model also plans the searches.
- The **others** stand in when the chosen one is at its limit or fails.

| Model | Name in the menu | Use |
| --- | --- | --- |
| `openai/gpt-oss-120b` | GPT-OSS 120B | Most accurate; the default |
| `openai/gpt-oss-120b:low` | GPT-OSS 120B Quick | Same model, less thinking: faster but less careful |
| `openai/gpt-oss-20b` | GPT-OSS 20B | Smaller, for simple lookups |
| `qwen/qwen3.8-27b` | Qwen 3.8 27B | A different model, for a second opinion; plans searches |

**Effort.** Add `:low`, `:medium` or `:high` to a GPT-OSS model to set how much it thinks. On Groq's free plan, avoid `:high`. Thinking counts towards the 3,072 tokens a reply may have by default. In our tests, three of six questions used all of it and got no answer from that model.

**Free plan limits** for this project's key, as seen in December 2026: 8,000 tokens a minute for each GPT-OSS model, and roughly 100 requests a day for each model. Qwen allows 7,000 tokens in and 1,000 out a minute. Groq changes these; check [your limits](https://console.groq.com/settings/limits). One question usually takes two requests, or three with a calculation.

**What happens at a limit** (`llm.py`):

1. If the chosen model is free again within 3 seconds, wait for it.
2. Otherwise another model answers, and the answer says so.
3. If all are busy, wait up to 20 seconds in total.
4. After that, show an error that says when to try again.

A reply without any text also counts as a failure. An invalid API key is reported at once, without trying other models.

## 7. Analytics

The Analytics page (`/analytics/:id`) shows one table of a spreadsheet. `Analyst` in `analytics.py` computes every figure with SQL over all rows; no model is involved. It chooses sensible defaults:

- The **figure** is the first numeric column whose name suggests a main amount (revenue, sales, cost and so on). Columns that look like ids, codes or years are not offered.
- **Breakdowns** use text columns with 2 to 50 different values and show the ten largest groups.
- The **trend** uses a date column, by day, month or year depending on the period.
- The **columns table** lists empty cells, different values, lowest, highest and average.

Users can choose the table, the figure, the calculation (sum, average, median, highest, lowest, count) and filters. Clicking a bar also filters.

**Insights** are written by the chosen model. It gets only the computed figures as text, never the rows, and is told not to guess at causes or add a currency. If the dates may start or end partway through a period, the facts say so.

## 8. Downloads

| Format | Made by |
| --- | --- |
| Word | `to_word` in `export.py` |
| Markdown | `to_markdown` in `export.py` |
| PDF | The browser's print dialog, with the `#print` styles in `index.css` |
| CSV | The browser, from a calculated result |

Word and Markdown files contain numbered sources. PDFs use the browser so the server needs no PDF program, and charts look as they do on screen. On a phone, "Save as PDF" is in the print or share sheet.

## 9. Data and storage

| Table | Holds |
| --- | --- |
| `documents` | Name, size, hash, status, error, index version |
| `chunks` | Passages, page number, vector |
| `conversations` | Title, scope: `null` for all documents, otherwise a list of ids |
| `messages` | Questions and answers, with a copy of the sources |
| `indexing_jobs` | When indexing started, to notice work that was cut off |
| `file_parts` | Blocks of files (Postgres), and large uploads sent in parts |
| `secrets` | The key that signs sessions |
| `sign_in_failures` | Recent wrong passwords |

| | Your own machine or Docker | Vercel |
| --- | --- | --- |
| Database | `data/app.db` (SQLite) | Postgres, from `DATABASE_URL` |
| Uploaded files | `data/uploads/` | `file_parts`, with a small cache on disk |
| Spreadsheet tables | `data/tables/*.duckdb` | `file_parts`, with the same cache |
| Embedding model | `data/models/` | Included in the deployment |

In Docker, the data folder is `/data`, and the embedding model is in the image.

**There are no migrations.** Tables are made with `create_all`, which adds new tables but never changes existing ones. If you add a column to an existing table, existing databases break. Either use a new table, or add a migration tool such as Alembic first.

To start over locally, stop the app and delete the `data` folder. This deletes all documents and chats.

## 10. API

Interactive documentation is at `/api/docs` while the app runs.

| Method and path | Purpose |
| --- | --- |
| `GET /api/health` | Is the app running, and can it read its database? |
| `GET /api/info` | Models, file types, upload limit |
| `GET`, `POST`, `DELETE /api/session` | Sign-in state, sign in, sign out |
| `GET /api/documents` | All documents |
| `POST /api/documents` | Upload a file |
| `PUT /api/documents/parts/{upload_id}/{number}` | One part of a large file (Vercel) |
| `POST /api/documents/parts/{upload_id}` | Combine the parts |
| `POST /api/documents/{id}/retry` | Index a failed document again |
| `GET /api/documents/{id}/file` | The original file |
| `GET /api/documents/{id}/tables` | The first rows of a spreadsheet |
| `POST /api/documents/{id}/analysis` | Dashboard figures |
| `POST /api/documents/{id}/insights` | Written insights (stream) |
| `DELETE /api/documents/{id}` | Delete a document |
| `GET /api/conversations?q=` | All chats, or a search |
| `POST /api/conversations` | New chat |
| `GET`, `PATCH`, `DELETE /api/conversations/{id}` | Read, rename or rescope, delete |
| `GET /api/conversations/{id}/export?format=docx&message=12` | Download as `docx` or `md`; leave out `message` for the whole chat |
| `POST /api/conversations/{id}/messages` | Ask a question (stream) |
| `POST /api/conversations/{id}/regenerate` | Answer the last question again (stream) |

Errors have the form `{"detail": "message for the user"}`.

Streams are server-sent events, each with JSON data. An answer sends:

| Event | Data |
| --- | --- |
| `status` | `{"stage": "searching" or "calculating", "searches": [...]}` |
| `sources` | The numbered sources |
| `notice` | `{"model": "..."}`: another model stepped in |
| `token` | A piece of the answer |
| `next` | Suggested questions |
| `done` | The saved message |
| `error` | A message for the user |

Insights send `notice`, `token`, and then `end` or `error`.

## 11. Frontend

| Folder | Contents |
| --- | --- |
| `api/` | `client.ts` (requests), `queries.ts` (TanStack Query hooks), `sse.ts` (stream reader), `types.ts` |
| `components/` | Sidebar, menus, selects, buttons, phone and download helpers |
| `features/chat/` | Chat page, input box, answer card, model picker, citations |
| `features/analytics/` | Analytics page, insights, columns table |
| `features/data/` | Bar and line charts, tables, number formatting |
| `features/library/` | Uploading and the document list |
| `features/sources/` | The panel that shows a cited passage |
| `features/session/` | Sign-in page |

- **`types.ts` is written by hand** and mirrors `backend/app/schemas.py`. Change both together.
- **Server data** lives in TanStack Query. A running answer lives in `AnswerProvider`, so it goes on while the user opens another page.
- **Citations.** `citations.ts` turns `[1]`, `[1, 2]` and `【1†…】` into links to the source panel. `export.py` recognises the same forms.
- **Charts** are plain SVG and HTML, without a chart library. `chart.ts` decides whether a result suits a bar or line chart.
- **Colours** are variables at the top of `index.css`. Components use names such as `bg-surface` and `text-muted`, never fixed colours, so both themes follow.
- **Phones.** Below 1024 px the sidebar becomes a drawer and the back button closes open panels. The layout follows the on-screen keyboard (`device.ts`) and keeps clear of the notch.

## 12. Settings

Every setting is a field in `backend/app/config.py`. Set it in `.env` or as an environment variable, in capitals.

| Setting | Default | Meaning |
| --- | --- | --- |
| `GROQ_API_KEY` | none | Key for Groq |
| `APP_PASSWORD` | none | Sign-in password, 10 characters or more. Empty means no sign-in, on your own machine only |
| `HOST`, `PORT` | `127.0.0.1`, `8010` | Where the app listens |
| `ALLOWED_HOSTS` | empty | Public host names, separated by commas |
| `DATABASE_URL` | empty | Postgres address. Empty means SQLite. `POSTGRES_URL` also works |
| `DATA_DIR` | `data` | Database and files |
| `MODELS_DIR` | `DATA_DIR/models` | Embedding model files |
| `LLM_PROVIDER` | `groq` | Any provider LangChain supports |
| `LLM_MODELS` | see [section 6](#6-models-and-limits) | Models, separated by commas |
| `LLM_TEMPERATURE` | `0.0` | Higher gives more varied wording |
| `HISTORY_TURNS` | `3` | Earlier questions the model sees |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Needs `onnx/model.onnx` and mean pooling |
| `MAX_UPLOAD_MB` | `50` (Vercel: `25`) | Largest file |
| `CHUNK_SIZE`, `CHUNK_OVERLAP` | `1000`, `150` | Passage size in characters |
| `OCR_ENABLED`, `TESSERACT_CMD` | `true`, found by itself | Scanned PDFs |
| `RETRIEVAL_K` | `6` | Best passages read with the text around them |
| `RETRIEVAL_CANDIDATES` | `24` | Matches considered for each search |
| `CONTEXT_CHARS` | `11000` | Text used for an answer |
| `FULL_CONTEXT_CHARS` | `16000` | Below this, everything is read |

- Raising `CONTEXT_CHARS` gives the model more to work with but uses up the free limit faster.
- `CHUNK_SIZE` and `CHUNK_OVERLAP` apply only to newly indexed documents, unless you also raise `chunking.VERSION`.

## 13. Tests and checks

```bash
cd backend
pytest
ruff check . && ruff format --check .

cd ../frontend
npm test
npm run build                     # also checks the types
```

Tests need no API key or network: `tests/fakes.py` has a stand-in model and embedder. The OCR test is skipped if Tesseract is missing.

To test with Postgres, as on Vercel, use an **empty, disposable** database:

```bash
TEST_DATABASE_URL=postgresql://postgres:test@localhost:5432/postgres pytest
```

| File | Covers |
| --- | --- |
| `test_chat.py` | Planning, searching, answering, saving |
| `test_documents.py` | Uploads, parsing, indexing, deletion |
| `test_tables.py` | Spreadsheet import, SQL sandbox |
| `test_analytics.py` | Dashboards, filters, insights |
| `test_export.py` | Word and Markdown |
| `test_llm.py` | Limits, switching, empty replies |
| `test_security.py` | Sign-in, headers, refused requests |

GitHub Actions (`.github/workflows/ci.yaml`) runs these checks on SQLite and Postgres for every pull request and every push to `main`. It also fails if the root `requirements.txt` is out of date.

## 14. Deployment

The [README](README.md#deploy) has the steps. This is what differs underneath.

**Vercel**

- A push to `main` updates the live site, if the project is connected to this repository.
- `vercel.json` runs `deploy/vercel-build.sh`, which builds the UI and downloads the embedding model. `index.py` then loads `backend/vercel_app.py`.
- It needs `DATABASE_URL`, `APP_PASSWORD` and `GROQ_API_KEY`. If one is missing, the site shows a page that says which.
- A request can be at most 4.5 MB, so the browser sends larger files in 4 MB parts.
- Nothing runs between requests, and indexing must finish within 5 minutes.
- There is no OCR.

**Docker**

- `docker compose up --build` runs it on your machine, with sign-in.
- Adding `-f compose.yaml -f deploy/compose.prod.yaml` puts Caddy in front, which takes care of HTTPS.
- Run one instance only, because the indexing queue is in memory.

**Adding or updating a Python package**

1. Edit `backend/requirements.txt`.
2. Pin the exact version in `backend/constraints.txt`.
3. Run `sh deploy/vercel-requirements.sh` (needs [uv](https://docs.astral.sh/uv/)) to write the root `requirements.txt`.
4. Commit all three files.

Keep packages small: Vercel limits the size of a deployment. That is why embeddings use ONNX Runtime and not PyTorch.

## 15. Security

- **Sign-in.** One shared password and one shared library. Sessions are signed, HTTP-only cookies that last 30 days. After ten wrong passwords in 15 minutes, an address has to wait. Changing the password signs everyone out.
- **No open server by accident.** `python -m app` refuses to listen beyond your machine without a password.
- **Requests.** Changes requested by other websites and unknown host names are refused. A content security policy is set on every page.
- **SQL from the model.** It runs in a separate DuckDB connection with read-only data: one `SELECT`, no files, no network, 15 seconds, 1 GB of memory.
- **Uploaded files** are never served as HTML. Prompts tell the model to ignore instructions inside documents.
- **What leaves the server.** Groq receives the question, recent messages, the passages found, and each document's name and opening words. For spreadsheets it receives column names, example values and results. Embedding, search, OCR and SQL run on the server.
- **Keys.** Keep them in `.env`, which Git ignores, or in the host's settings. Never commit them.

## 16. How to change things

| To | Do this |
| --- | --- |
| Support a file type | Add a function with `@parser(".ext")` in `parsers.py` that returns `Page` objects. The UI picks it up. |
| Add a model | Add its id to `LLM_MODELS`, and a name and hint to `frontend/src/features/chat/models.ts`. |
| Use another provider | Install its LangChain package, then set `LLM_PROVIDER`, `LLM_MODELS` and its API key. |
| Change how answers read | Edit `ANSWER_PROMPT` in `chat.py`. |
| Change the look | Edit the colours at the top of `index.css`. |
| Rename the app | Change `brand.ts`, `index.html`, `public/site.webmanifest`, the title in `main.py` and the prompts in `chat.py`. |
| Change the logo | Replace the icons in `frontend/public/`. |
| Add a setting | Add a field to `Settings` in `config.py`. |
| Add an API route | Add it in `api/`, with its shapes in `schemas.py` and `types.ts`. |
| Add a page | Add a `Route` in `App.tsx` and a link in `Sidebar.tsx`. |
| Show users an error | Raise an `AppError`, or one of its kinds in `errors.py`. Other errors are logged and not shown. |
| Add a dashboard calculation | Add it to `AGGREGATES` in `analytics.py`, `Aggregate` in `schemas.py`, and the Analytics page. |

## 17. Troubleshooting

| Problem | Cause and fix |
| --- | --- |
| "No API key is configured" or "rejected the API key" | Set a valid `GROQ_API_KEY` in `.env` and restart. |
| "The Groq plan's limit is used up for every model" | Wait for the time shown, or use a paid Groq plan. |
| Another model answered | The chosen one was at its limit or failed. The log has the reason. |
| A change to the UI does not show | Run `npm run build`, then reload. |
| Page not found at `localhost:8010`, but `/api/docs` works | The UI was not built before the app started. Build it and restart. |
| "Invalid host header" | Add the host name to `ALLOWED_HOSTS`. |
| "No text was found in this file" | It is probably a scan. Install Tesseract and upload it again. |
| "Indexing took too long and was stopped" | Vercel's 5 minute limit. Use a smaller file. |
| Vercel shows a setup page | Add the setting it names, then redeploy. |
| First visit on Vercel is slow | The function is starting. This can take 20 seconds or so. |
| "no such column" after changing `db.py` | There are no migrations. See [section 9](#9-data-and-storage). |
| CI says `requirements.txt` differs | Run `sh deploy/vercel-requirements.sh` and commit the result. |
| Frontend tests fail strangely on Windows | Open the folder with a capital drive letter: `cd C:\...`, not `c:\...`. |

Logs appear in the terminal, in `docker compose logs app`, or under Logs in the Vercel project.

## 18. Known limits

- **No user accounts.** Everyone with the password sees and can delete everything.
- **Models make mistakes.** Figures from spreadsheets are computed exactly, but the model decides what to compute. The SQL is shown with each result.
- **Large libraries.** The model sees the most relevant passages, not everything. Summaries of very long documents cover an even selection.
- **Search in other languages.** The embedding model and the word search work best with English documents.
- **The free plan** suits one person or light use by a few. Several people at once will reach the limits.
- **One instance** outside Vercel.
- **Phones** were tested in simulated iPhone, Android and iPad browsers, not on real devices.
