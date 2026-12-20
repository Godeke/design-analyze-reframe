"""FastAPI application and local-first CLI server entrypoint for Design-Analyze-Review."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from dar import __version__
from dar.api.routes_analyze import router as analyze_router
from dar.api.routes_design import router as design_router
from dar.api.routes_review import router as review_router


def _find_frontend_dir() -> Path:
    """Locate the static Vanilla JS frontend directory across editable, wheel, and cwd layouts."""
    here = Path(__file__).resolve()
    candidates = [
        here.parents[2] / "frontend",  # editable repo layout: <repo>/src/dar/main.py -> <repo>/frontend
        here.parent / "frontend",  # packaged alongside dar module
        Path(sys.prefix) / "share" / "dar" / "frontend",  # wheel data-files install layout
        Path.cwd() / "frontend",
    ]
    for path in candidates:
        if path.is_dir() and (path / "index.html").is_file():
            return path
    return candidates[0]


def create_app() -> FastAPI:
    app = FastAPI(
        title="Design–Analyze–Review",
        version=__version__,
        description="Local-first, hosted-ready academic research workbench: Design, Analyze, Review.",
    )

    cors_raw = os.environ.get("DAR_CORS_ORIGINS", "").strip()
    if cors_raw:
        origins = [o.strip() for o in cors_raw.split(",") if o.strip()]
        app.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    app.include_router(design_router)
    app.include_router(analyze_router)
    app.include_router(review_router)

    frontend_dir = _find_frontend_dir()
    if frontend_dir.is_dir():
        app.mount("/static", StaticFiles(directory=str(frontend_dir)), name="static")

        @app.get("/", include_in_schema=False)
        def index() -> FileResponse:
            return FileResponse(str(frontend_dir / "index.html"))

    return app


app = create_app()


def cli() -> None:
    parser = argparse.ArgumentParser(
        prog="dar",
        description="Run the Design–Analyze–Review local research server.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload for development")
    args = parser.parse_args()
    uvicorn.run("dar.main:app", host=args.host, port=args.port, reload=args.reload)


if __name__ == "__main__":
    cli()
