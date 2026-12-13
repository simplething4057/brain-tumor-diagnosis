from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager

import asyncio

from core.config import settings
from db.database import init_db
from db.migrate_add_columns import run_migrations
from api.routes import router
from api.rag_routes import router as rag_router
from api.auth_routes import router as auth_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_db()
    await asyncio.to_thread(run_migrations, settings.database_url)
    yield


app = FastAPI(
    title="Brain Tumor Diagnosis API",
    description="GLI / MEN / MET 3종 뇌종양 분류 및 방사선 소견 생성 API",
    version="1.0.0",
    lifespan=lifespan,
)

_cors_origins = [o.strip() for o in settings.cors_origins.split(",")]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=settings.cors_origins != "*",
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)
app.include_router(rag_router)
app.include_router(auth_router)


@app.get("/health")
async def health():
    return {"status": "ok"}
