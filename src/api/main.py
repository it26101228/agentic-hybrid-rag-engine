import os
from contextlib import asynccontextmanager

from fastapi import FastAPI

from src.api.schemas import HealthResponse
from src.database.db_manager import (
    get_connection,
    init_db,
    list_all_products,
    seed_default_products,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    conn = get_connection()
    try:
        init_db(conn)
        seed_default_products(conn)
    finally:
        conn.close()

    app.state.qdrant_mode = os.getenv("QDRANT_MODE", "local").strip().lower()
    yield


app = FastAPI(
    title="Tech Vault Agentic Hybrid RAG API",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    conn = get_connection()
    try:
        count = len(list_all_products(conn))
    finally:
        conn.close()

    return HealthResponse(
        status="ok",
        mode=app.state.qdrant_mode,
        products_count=count,
    )