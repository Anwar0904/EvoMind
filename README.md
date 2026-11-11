# EvoMind

LLM-guided evolutionary framework for the automated discovery and optimization of machine learning pipelines.

## Windows setup

Python 3.13 is the version used by the project's CI; Node.js 20.9 or newer is required.

From the repository root, create a virtual environment and install the Python dependencies:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-web.txt -r requirements-ai.txt -r requirements-ci.txt
```

Install the frontend dependencies from the frontend directory:

```powershell
Push-Location frontend
npm ci
Pop-Location
```

The backend reads `DATABASE_URL` from the repository-root `.env` file. Create or update that file with a connection string for a running PostgreSQL database; `.env.example` shows the required variable. Apply the migrations before using database-backed endpoints:

```powershell
.\.venv\Scripts\python.exe -m alembic upgrade head
```

## Run locally

Start the API from the repository root:

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --reload
```

In another terminal, start the frontend:

```powershell
Push-Location frontend
npm run dev
Pop-Location
```

Open [http://localhost:3000](http://localhost:3000). The frontend uses `API_BASE_URL` from `frontend/.env.local` when set; otherwise it connects to `http://127.0.0.1:8000`.

Run the AI unit tests with:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -q
```

The API and database tests require PostgreSQL to be running and migrations applied:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_health_api.py tests/test_database.py -q
```
