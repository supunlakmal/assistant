# Frontend

Streamlit UI that talks to the FastAPI backend.

## Setup (Windows PowerShell)

```powershell
cd frontend
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run

Start the backend first (see `../backend/readme.md`), then:

```powershell
streamlit run app.py
```

Opens at http://localhost:8501. The backend address defaults to
`http://127.0.0.1:8000` (not `localhost`: on Windows that tries IPv6 first and
adds ~2 s per request); override it with the `BACKEND_URL` environment variable
(e.g. `$env:BACKEND_URL = "http://backend:8000"` for Docker).

## Screens by role

Log in with the demo users from the root README. The sidebar lists only the screens
the user's role allows. All screens are working features except the Admin Console,
which is a placeholder showing that only admins get through.

| Screen | Viewer | Analyst | Admin |
|---|---|---|---|
| 💬 Chat | ✓ | ✓ | ✓ |
| 🔎 Knowledge Search | ✓ | ✓ | ✓ |
| 📊 Analytics | | ✓ | ✓ |
| 🔌 Enterprise Data (MCP) | | ✓ | ✓ |
| 🛠️ Admin Console | | | ✓ |
| 🔐 My Access | ✓ | ✓ | ✓ |

Hiding pages is only for convenience: every backend endpoint checks the role
itself (chat, search, analytics, MCP and the `/screens/...` endpoints). **My Access** calls
all of them with your token and shows which the backend allows (200) or refuses
(403).

## Layout

- `app.py`: entrypoint, login and role-filtered navigation
- `api.py`: backend client and session helpers
- `views/`: one file per screen
