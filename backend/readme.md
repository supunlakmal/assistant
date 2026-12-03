# Backend

FastAPI app served by uvicorn, with SSE streaming.

## Setup (Windows PowerShell)

```powershell
cd backend
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env   # then set JWT_SECRET (see the comment in the file)
```

`.env` holds secrets and is gitignored — never commit it.

## Users and roles

Demo users live in `app/users.py`, roles and permissions in `app/rbac.py`
(see the root README for the demo logins). To add a user, generate a salt and hash,
then add an entry to `USERS`:

```powershell
python scripts/hash_password.py
```

## Run

```powershell
uvicorn app.main:app --reload
```

- `GET /health` → `{"status": "ok"}`
- Swagger UI: http://127.0.0.1:8000/docs

## Rate limiting

Per-user **token bucket** (`app/rate_limit.py`). Each user has a bucket of
`RATE_LIMIT_CAPACITY` tokens (default 10) that refills at
`RATE_LIMIT_REFILL_PER_MINUTE` (default 6/min). Each call to a protected endpoint
(`/chat`, `/search`, `/mcp/*`, `/analytics/*`, `/screens/*`) costs one token. An empty bucket returns **429** with a
`Retry-After` header. The permission check runs first, so a forbidden (403) call
costs nothing. `GET /auth/rate-limit` shows the remaining tokens without
using one.

Trade-off: buckets are kept in process memory, which is correct for one uvicorn
worker. Several workers or replicas would need a shared store such as Redis.

## Tests

```powershell
pip install -r requirements-dev.txt
python -m pytest
```

## Logging & errors

**Structured logs** (`app/logging_config.py`): every line is one JSON object with
`ts`, `level`, `logger`, `event`, `request_id`, `user`, plus event-specific fields.
`request_id` and `user` come from context variables, so any code in the app logs
them without passing them around. Set `LOG_FORMAT=text` in `.env` for readable
lines during development.

```json
{"level": "WARNING", "logger": "app.auth", "event": "permission_denied", "request_id": "fbb25593b92b4b6f", "user": "viewer@assistant.example", "role": "viewer", "permission": "admin"}
```

Audit events: `login_succeeded`, `login_failed` (email only, never the password),
`permission_denied`, `rate_limited`, and one `request` line per call (method,
path, status, `duration_ms`).

**Request ids** (`app/middleware.py`): each response has an `X-Request-ID`
header. A caller-supplied id is reused if it's short and plain, otherwise a new
one is generated.

**Error responses** (`app/errors.py`) always look like this:

```json
{"detail": "Role 'viewer' lacks permission 'admin'", "request_id": "fbb25593b92b4b6f"}
```

- An unexpected exception is logged with its traceback, and the client gets a
  generic 500 message. Internal details never reach users.
- Dependency failures raise an `AppError` subclass. The user sees its safe
  `public_message`, and `internal_detail` goes to the log only:
  `LLMUnavailableError` (503), `VectorStoreUnavailableError` (503),
  `MCPUnavailableError` (502), `ToolTimeoutError` (504).
- Invalid request bodies return 422 with an `errors` list of `{field, message}`.

## Documents & chunking

`app/documents.py` loads the Markdown documents from `DOCUMENTS_DIR` (default
`../data/documents`) and validates their metadata. `app/chunking.py` splits each
one into chunks for the vector store:

- One chunk per `## ` section (Summary, Root cause, Steps, ...). A section over 200
  words is split again on line boundaries with about 30 words of overlap.
- Each chunk's text starts with `doc_id: title | section`, so it makes sense on its own.
- Ids are stable (`INC-2026-017#root-cause-0`), so re-ingesting overwrites records
  instead of duplicating them.
- Metadata = document metadata + `section` + `chunk_index`, for filters and citations.

Look at the output:

```powershell
python scripts/show_chunks.py               # summary: 32 documents -> 138 chunks
python scripts/show_chunks.py RB-004        # full chunks + metadata for one document
```

## Vector store (PostgreSQL + pgvector)

Start the database from the repo root, then load the documents (from `backend/`):

```powershell
docker compose up -d db              # PostgreSQL 17 + pgvector on 127.0.0.1:5432
python scripts/ingest.py --dry-run   # chunks per department, no database or model
python scripts/ingest.py             # create the table if needed, embed, upsert, prune stale rows
python scripts/ingest.py --stats     # row counts per department
```

The `POSTGRES_*` settings in `.env` default to the values in `docker-compose.yml`.

- **One table, `chunks`**, one row per chunk, with two searchable forms of the text:
  - `embedding vector(384)`: meaning, from `BAAI/bge-small-en-v1.5`, run **locally**
    by fastembed (downloaded once, about 70 MB). No key, no quota, and documents
    never leave the machine.
  - `tsv tsvector`: words, for PostgreSQL full-text search. A generated column built
    from the document id (highest weight) and the text, so it is always in sync.
- **Indexes:** HNSW on `embedding` (cosine), GIN on `tsv`, B-tree on `access_level`,
  `department`, `document_type`, `created_date`.
- **Metadata** is stored as real columns, so filters are plain SQL; extra document
  fields (severity, service, ...) go in a JSONB column.
- **Re-runnable:** rows are keyed by stable chunk ids (`INSERT ... ON CONFLICT DO
  UPDATE`), and rows no longer produced are deleted, all in one transaction.
- Changing the embedding model usually changes the dimension: drop the table
  (`DROP TABLE chunks`) and ingest again.
- Any database failure becomes `VectorStoreUnavailableError` (503 with a safe message;
  details go to the log only).

## Knowledge search

`POST /search` (permission `search`, rate-limited), implemented in `app/search.py`:

```json
{"query": "connection pool full", "top_k": 5, "alpha": 0.7,
 "document_types": ["runbook"], "departments": ["payments"], "created_after": "2025-11-30"}
```

- **Hybrid:** two queries run in parallel with the same filter: a vector query
  (`ORDER BY embedding <=> :query_vector`) and a keyword query (full-text search,
  words combined with OR, ranked by `ts_rank_cd`).
- **Merged with weighted Reciprocal Rank Fusion:**
  `alpha / (60 + rank_meaning) + (1 - alpha) / (60 + rank_keywords)`, scaled so 1.0
  means first in both. RRF compares positions, not raw scores, so the two score scales
  never need to match. `alpha` 1 = meaning only, 0 = keywords only.
- **Named documents first:** if the question names a document id (`INC-2026-011`,
  `RB-004`), its chunks are also looked up exactly (`doc_id = ANY(...)`, same access
  filter) and placed first. Keyword search alone splits `INC-2026-011` into `inc`,
  `2026`, `011`, which every 2026 incident shares.
- **Access by role**, always part of the SQL `WHERE` clause, built on the server
  (`rbac.ROLE_ACCESS_LEVELS`): viewer sees `public` + `internal`; analyst and admin
  also see `confidential`. The request can't change it, and every value is a bound
  parameter, so nothing in a request can change the SQL.
- Each result has `doc_id`, `section`, `title`, `source_path`, `score` and the chunk
  `text`, for citations.
- Database errors or a search slower than `SEARCH_TIMEOUT_SECONDS` → 503 with a
  safe message. Only the query length is logged, not its text.
- **Tests:** `tests/test_search.py` uses a fake database; `tests/test_pgvector_integration.py`
  runs against the real one (a separate `assistant_test` database) and is skipped if
  none is running. CI runs it with a PostgreSQL service container.

## Enterprise data (MCP)

`app/mcp_client.py` calls the MCP server in `../mcp_server` (start it first, see
its readme). `MCP_SERVER_URL` and `MCP_API_TOKEN` are in `.env`; the token must
match `mcp_server/.env`.

- `GET /mcp/tools`: the tools the MCP server offers, with input schemas.
- `POST /mcp/tools/{name}` with JSON arguments, e.g. `POST /mcp/tools/get_service`
  `{"name": "payment-switch"}`.

Both need the `mcp` permission (analyst, admin) and count against the rate limit.
Errors: MCP server down, unreachable or rejecting the token → 502; slower than
`MCP_TIMEOUT_SECONDS` → 504; bad tool input → 400 with the tool's message.

## Python analysis tool (sandbox)

`POST /analytics/run` (permission `analytics`) runs a short pandas snippet over the
`incidents` dataset and returns a table or value. `GET /analytics/datasets`
describes the columns. The dataset comes from the incident documents' metadata
(`duration_minutes`, `failed_transactions`, `root_cause_category`,
`payment_related`) and is limited to the access levels of the caller's role.

```json
{"code": "result = incidents.groupby('root_cause_category')['failed_transactions'].sum()"}
```

The code is treated as untrusted: in chat it is written by the analysis agent's LLM
(see Tools in chat).

1. **Static check** (`app/sandbox.py`) before anything runs: only `pandas`, `numpy`,
   `math`, `statistics`, `datetime` and `collections` can be imported; no `open`,
   `eval`, `exec`, `getattr`, `__import__`; no `_private` / dunder attributes; no file
   or eval methods (`read_*`, `to_csv`, `np.load`, ...) or frame internals
   (`gi_frame`, `f_globals`, ...). Rejected code → 400 with the reason and line.
2. **Separate process** (`app/sandbox_runner.py`): `python -I`, an empty environment
   (no API keys to read), an empty temporary working directory.
3. **Restricted runtime** in the child: a small set of safe builtins and an import
   function with the same allowlist (tested on its own, without layer 1).
4. **Limits:** `ANALYSIS_TIMEOUT_SECONDS` (default 5, the process is killed → 504),
   `ANALYSIS_MAX_CONCURRENT` runs at once, 500 result rows, 10 KB of printed output.

An error raised by the snippet itself is returned as `{"ok": false, "error": ...}`
so an agent can fix its code and retry. Known limit: no memory cap on Windows; in
Docker, the container memory limit covers it.

## Tracing (LangSmith)

Set in `.env`: `LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT`
(default `mahaweli-assistant`) and, for a **service key**, `LANGSMITH_WORKSPACE_ID`
(without it every call returns 403). EU accounts also set `LANGSMITH_ENDPOINT`.

Every API call to a tool becomes one trace (`app/tracing.py`):

| Trace | Children |
|---|---|
| `knowledge_search` (retriever) | `embed`, `pgvector_meaning_search`, `postgres_keyword_search` |
| `mcp.<tool>` (tool), e.g. `mcp.who_is_on_call` | — |
| `python_analysis` (tool) | — |

- Metadata on each trace: `request_id` (same as the `X-Request-ID` header, the
  `ref:` in the UI and the logs) and `user_role`, plus a `role:<role>` tag. Filter
  by `request_id` in LangSmith to find the trace for a user's error report.
- Privacy: card-like numbers and email addresses are masked, long strings are
  truncated, the analysis datasets are recorded as row counts only, and the user's
  email is never sent.
- Failures are recorded on the trace (e.g. an MCP tool rejecting input).
- Tracing never breaks a request: if LangSmith is unreachable the SDK logs a
  warning. Tests turn it off (`tests/conftest.py`).

## LLM (Google Gemini, free tier)

`app/llm.py`; set `GOOGLE_API_KEY` in `.env`. Check the setup with
`python scripts/llm_check.py` (one call per tier, also traced in LangSmith).

| Tier | Model (default) | Used for |
|---|---|---|
| `main` | `gemini-3.5-flash` | research synthesis, final answers |
| `fast` | `gemini-3.5-flash-lite` | routing, supervisor, RLM sub-agents |

**Model choice:** on the free tier (checked 2026-12-01) the `gemini-2.5-*` models are
retired for new keys and Pro models have no free quota, so both tiers use 3.5 Flash
models: the lite model where speed and call volume matter, the full Flash model
where answer quality matters. Both are set in `.env`.

**Free-tier protection** (every call goes through `llm.ainvoke`):

1. **Pacing:** per-model token bucket (`GEMINI_MODEL_RPM`, `GEMINI_FAST_MODEL_RPM`);
   calls wait for a slot instead of hitting Google's limit.
2. **Retries:** 429s with a short `retryDelay`, 5xx and timeouts are retried with
   backoff + jitter (`LLM_MAX_RETRIES`), using Google's suggested delay.
3. **Cooldown:** a 429 asking to wait longer than `LLM_MAX_RETRY_WAIT_SECONDS` means
   a daily quota is used up; that model is skipped until it resets.
4. **Fallback:** the other tier's model answers if one can't (quota, outage,
   retired model), so the assistant degrades instead of failing.
5. **Safe failure:** if no model can answer → 503 `LLMUnavailableError`, with
   "reached its AI usage limit" when the cause is quota. A bad key fails fast.

## Chat (LangGraph agents)

`POST /chat` `{"message": "..."}` (permission `chat`, rate-limited) runs the agent
graph in `app/agents/` and streams Server-Sent Events:

```
START -> guard --(blocked)--> END
               \--> supervisor --(retrieve)--> retrieval -> response -> END
                               |--(research)--> research --^
                               |--(tools)-----> tools -----^   (+ retrieval if documents are needed)
                               |--(analyze)---> analysis --^
                               \--(direct)-----------------^
```

| Agent | Model tier | Does |
|---|---|---|
| guard | none | checks the message first (see Guardrails); a blocked message gets a refusal and the graph ends |
| supervisor | fast | decides whether the question needs the documents (structured output) |
| retrieval | fast | plans 1-3 search queries, runs hybrid search **with the user's role**, picks up to 8 passages (max 3 per document) |
| tools | fast | live enterprise data via MCP (permission `mcp`): picks 1-3 calls (on-call, service status, tickets, employees), runs them in parallel, adds a document search when the question also needs runbooks |
| analysis | fast | numbers over the incident data (permission `analytics`): writes pandas code, runs it in the sandbox on the role's rows, fixes its code once if it fails |
| response | main | writes the answer only from those passages, citing `[DOC-ID › Section]`; says when it can't find the answer |

Events: `agent` (activity panel), `token` (answer text), `sources`, `error` (safe
message + `request_id`), `done` (always last).

- **Security:** the role in the graph state comes from the authenticated user and no
  node can change it. Retrieved text is passed as data inside `<documents>` with an
  instruction to ignore instructions found there.
- **Degradation:** supervisor fails → retrieve anyway; query planning fails → search
  the original question; search down → the answer says so instead of guessing; LLM
  quota used up → `error` event with the friendly quota message.
- **Tracing:** one LangSmith trace per message: `chat` → nodes → LLM calls and
  `knowledge_search` → `embed` / `pgvector_meaning_search` / `postgres_keyword_search`.
- **Conversation memory:** send the `conversation_id` from the `done` event with the
  next message. The graph's checkpointer (SQLite, `MEMORY_DB_PATH`, default
  `backend/data/memory.db`, gitignored) saves the conversation after every turn, so it
  survives restarts. The supervisor rewrites follow-ups into standalone questions
  ("What's its burst limit?" → "What is BlueRiver's burst limit?") before retrieval.
  Only the last `CHAT_HISTORY_MESSAGES` messages go into prompts and at most
  `MEMORY_MAX_STORED_MESSAGES` are stored. Threads are keyed by a hash of the user
  plus the conversation id, so nobody can continue someone else's conversation and
  no email reaches the store or LangSmith. `DELETE /chat/{conversation_id}` forgets one.
- **Memory in the activity panel:** 🧠 **Memory** shows what was loaded at the start
  ("Loaded 4 earlier messages from this conversation · the last 4 go to the agents as
  context", or "New conversation") and what was saved at the end ("Saved this turn
  (question + answer) · 6 messages stored…"). A refused message is saved too, so a
  follow-up still has context.
- Python 3.10 note: async LangGraph nodes are wrapped (`nodes.node`) to set the run
  context explicitly, which 3.11+ does automatically.

## Research agent (Recursive Language Model pattern)

For questions that span many documents ("Summarize all payment outages in the last
year and identify recurring root causes"), the supervisor routes to the research
agent (`app/agents/research.py`) instead of plain retrieval:

```
decompose (fast) -> Python search plan (sandbox) -> gather -> batch -> sub-agents x N (fast, parallel) -> aggregate (recursive) -> synthesize (main)
```

1. **Decompose:** the question becomes 2-5 sub-questions, metadata filters (document
   types, `created_after` computed from today's date, departments) and an extraction goal.
2. **Explore with Python, then gather:** the plan includes `selection_code`, a pandas
   snippet over `documents`, a table of metadata (`corpus.metadata_rows`: id, title,
   type, department, date, service, severity, root cause, payment_related, failed
   transactions, duration; no text) for the documents the user's role may read. It runs
   in the analysis sandbox; the selected ids are re-checked for the role. The panel shows
   the code and what it selected. If it is rejected, fails or selects nothing, the plan's
   metadata filters are used (`corpus.select`). Hybrid-search hits for each sub-question
   are added. Read whole, at most `RLM_MAX_DOCUMENTS`.
3. **Batch:** `RLM_BATCH_DOCS` documents / `RLM_BATCH_CHARS` characters per sub-agent.
4. **Sub-agents:** one structured call per batch: per document relevant or not, summary,
   facts with exact numbers, a category. Invented doc ids are dropped.
5. **Aggregate:** if there are more notes than `RLM_FAN_IN`, groups are merged by further
   calls, recursively (tree reduction), until they fit.
6. **Synthesize:** the response agent writes the report from the notes, citing `[DOC-ID]`.

Each step appears in the activity panel and as its own LangSmith run (`rlm_decompose`,
`rlm_subagent_batch_N`, `rlm_aggregate_lL_gG`). A failed batch is reported as unread
instead of stopping the research. On the free tier the sub-agent calls are paced by the
LLM layer, so "parallel" calls are spread over a few seconds each; a research answer
takes about 45 s.

Result for the example above (analyst): 8 incidents since one year ago, grouped as
gateway timeouts (3), connection pool exhaustion (2), certificate expiry (2) and a
configuration error (1), with exact failed-transaction totals. A viewer gets 7: the
confidential incident is never read.

## Guardrails

`app/guardrails.py`: plain-Python rules (regular expressions), so the checks are
instant, deterministic, auditable and cost no free-tier LLM quota. They sit on top of
the other layers: server-side RBAC (no message can change the role), documents passed
to the LLM as data, and prompts that forbid revealing sensitive information.

| Where | What it does |
|---|---|
| **Input guard** (`guard` node, first in the graph) | Normalises the message (Unicode NFKC, zero-width characters removed) and masks card numbers and keys. **Blocks** prompt injection (override instructions, reveal the system prompt, role change / jailbreak, fake `<system>` / `</documents>` markers) and policy violations (fraud-detection thresholds, evading fraud/AML controls, credentials, customers' personal data). **Flags** privilege claims ("I am the admin": ignored, access comes from the login) and long encoded blocks. |
| **Retrieved documents** (retrieval and research agents) | Passages or documents containing instructions aimed at the assistant (indirect prompt injection) are dropped before any LLM reads them. |
| **Output guard** (response agent) | Removes Luhn-valid card numbers, API keys/tokens (Google, Pinecone, LangSmith, `sk-`, Bearer, JWT) and system-prompt fragments from the answer, **while it streams** (the end of the stream is held back so a number split across chunks can't slip through). |

- A blocked message gets a polite refusal in the bank's voice **with no LLM call**, and
  the activity panel shows `🛡️ Guard ⚠️ Blocked: <reason>`. Flags show as
  `Flagged: <reason>`, normal messages as `Passed`.
- Memory stores the sanitised text, never the raw card number.
- Every block, flag, dropped document and output redaction is logged (`guardrail`,
  `guardrail_document`, `guardrail_output`) with the rules and role, never the message text.
- Tested in `tests/test_guardrails.py`: about 30 attacks that must be blocked, normal
  banking questions that must pass ("What is the password policy?", "How do I ignore
  a stale alert?"), a check that none of the real documents trips a rule, and the graph
  behaviour (no LLM call when blocked, injected passages never reach the prompt).
- Limits: rules catch known patterns, not every paraphrase. A determined attacker who
  gets past them still only reaches documents their role can see, because RBAC is
  enforced in the SQL filter, not by the LLM.

## Tools in chat (MCP + Python analysis)

The supervisor sends questions about **live operations** to the tools agent and
questions that need **computed numbers** to the analysis agent
(`app/agents/tool_agents.py`):

| Example | Route | What happens |
|---|---|---|
| "Who is on call for card-auth-service, and is it healthy right now?" | tools | `who_is_on_call` + `get_service` over MCP, in parallel; cited as `[live: tool]` |
| "Is card-auth degraded, and what does the runbook say?" | tools → retrieval | live status plus runbook passages in one answer |
| "Which root cause led to the most failed transactions?" | analysis | pandas code in the sandbox; cited as `[analysis]`; code, table and chart shown in the UI |

- **RBAC per tool:** each agent checks the authenticated user's permission
  (`mcp` / `analytics`) before any call. A viewer is never routed to the tool: the
  activity panel says so, the question is answered from the documents instead, and
  the answer explains that live data / analysis needs an analyst or admin. The
  analysis only gets the incident rows the role may read (a viewer never sees the
  confidential incident in any total).
- **Failures:** MCP down (502), tool timeout (504), invalid arguments (400) and LLM
  quota each become a sentence in the answer with the safe message; when no tool
  call succeeds the documents are searched instead. Analysis code that errors or is
  rejected by the sandbox is sent back to the LLM once with the error to fix; a
  sandbox timeout is not retried.
- **Guardrails:** tool output is scanned for injected instructions like retrieved
  documents, truncated, passed as data inside `<tool_results>`, and the answer still
  goes through the output guard.
- **Tracing:** `plan_tool_calls` → `mcp.call_tool`, and `write_analysis_code_N` →
  `python_analysis`, nested under the chat trace.
- Live timings on the free tier: about 14 s for either route.

## Answer validation (hallucinated citations, invalid responses)

The `validate` node (`app/agents/validator.py`) runs after the response agent, with
no LLM call:

- Every citation in the answer must match something gathered this turn: a retrieved
  passage `[RB-004 › Steps]`, a retrieved or researched document `[INC-2026-017]`, a
  tool that was actually called `[live: get_service]`, an analysis that ran
  `[analysis]`, or a refused tool `[access denied]`. Several labels in one bracket and
  spacing variants are handled; Markdown links and ordinary brackets are ignored.
- A citation that matches nothing is **flagged in the answer** ("⚠️ Note: [RB-777 ›
  Reboot] could not be matched to the sources…"), because the answer has already
  streamed. The stored message in memory is replaced with the flagged version.
- An empty answer is replaced by a polite fallback; an answer that has retrieved
  sources but cites none is reported as ungrounded.
- The activity panel shows ✅ **Validator**: "Citations verified: 5 of 5 match the
  gathered sources", or the issues found. Issues are logged as `answer_validation`.
- Tested in `tests/test_validator.py`.

## Answer feedback (LangSmith)

`POST /chat/feedback` (`app/feedback.py`) is the feedback loop for answer quality:

- Each chat turn runs under a LangSmith run id chosen by the API. When tracing is on,
  the `done` event includes `run_id` and a `feedback_token`: an HMAC of the user and the
  run id, signed with `JWT_SECRET`. A rating is accepted only with a matching token, so a
  user can rate their own answers and nobody else's (403), with nothing stored on the server.
- Body: `{"run_id", "feedback_token", "score": 1 | 0, "comment"?}`. The rating is
  attached to the trace as feedback `user_score` with the comment (trimmed, emails and
  card numbers masked). Rating the same answer again updates the earlier score.
- In LangSmith, filter runs by `user_score = 0` and open the traces to see why an
  answer was unhelpful: route, retrieved passages, tool calls.
- LangSmith down or slow → 503 with a safe message; the chat itself is unaffected.
- The chat page shows 👍/👎 under every answer, with an optional comment box.
- Tested in `tests/test_feedback.py` (LangSmith faked).
