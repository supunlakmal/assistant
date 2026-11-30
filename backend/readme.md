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
