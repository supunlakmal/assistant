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

## Run

```powershell
uvicorn app.main:app --reload
```

- `GET /health` → `{"status": "ok"}`
- `GET /stream` → demo SSE stream (`curl -N http://127.0.0.1:8000/stream`)
- Swagger UI: http://127.0.0.1:8000/docs
