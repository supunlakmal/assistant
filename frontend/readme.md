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
`http://localhost:8000`; override it with the `BACKEND_URL` environment variable
(e.g. `$env:BACKEND_URL = "http://backend:8000"` for Docker).
