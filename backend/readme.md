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
- `GET /stream` → demo SSE stream (`curl -N http://127.0.0.1:8000/stream`)
- Swagger UI: http://127.0.0.1:8000/docs

## Rate limiting

Per-user **token bucket** (`app/rate_limit.py`). Each user has a bucket of
`RATE_LIMIT_CAPACITY` tokens (default 10) that refills at
`RATE_LIMIT_REFILL_PER_MINUTE` (default 6/min). Each call to `/stream` or
`/screens/*` costs one token. An empty bucket returns **429** with a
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
