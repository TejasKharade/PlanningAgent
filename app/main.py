from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router

app = FastAPI(
    title="Planning Agent API",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)

BASE_DIR = Path(__file__).resolve().parent.parent

frontend_dir = BASE_DIR / "frontend"

app.mount(
    "/static",
    StaticFiles(directory=frontend_dir),
    name="static"
)


@app.get("/")
def serve_frontend():
    return FileResponse(frontend_dir / "index.html")