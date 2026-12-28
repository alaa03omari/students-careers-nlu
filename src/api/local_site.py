"""Serve the compiled workspace and API from one loopback process."""
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from src.api.main import app as api


@asynccontextmanager
async def lifespan(app):
    async with api.router.lifespan_context(api):
        yield


site=FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
site.mount("/api", api)
dist=Path(__file__).resolve().parents[2]/"frontend/dist/careers"
site.mount("/", StaticFiles(directory=dist,html=True,check_dir=False),name="workspace")
