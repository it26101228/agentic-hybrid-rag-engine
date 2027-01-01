import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, Header, HTTPException

from src.agent.agent_runner import build_shop_agent
from src.api.sanitizer import sanitize_agent_response
from src.api.schemas import ChatRequest, ChatResponse, HealthResponse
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

@app.post("/chat", response_model=ChatResponse)
def chat_endpoint(
    payload: ChatRequest,
    x_groq_api_key: str | None = Header(default=None, alias="X-Groq-Api-Key"),
) -> ChatResponse:
    try:
        agent = build_shop_agent(api_key=x_groq_api_key)
    except ValueError as exc:
        raise HTTPException(
            status_code=401,
            detail="Missing Groq API key. Provide X-Groq-Api-Key header.",
        ) from exc

    try:
        raw_result = agent.run(payload.query)
    except Exception as exc:
        err_text = str(exc).lower()
        if "429" in err_text or "rate limit" in err_text or "rate_limit" in err_text:
            raise HTTPException(
                status_code=429,
                detail="Groq rate limit reached. Please retry shortly.",
            ) from exc
        if "401" in err_text or "invalid api key" in err_text or "invalid_api_key" in err_text:
            raise HTTPException(
                status_code=401,
                detail="Invalid Groq API key.",
            ) from exc
        raise HTTPException(
            status_code=502,
            detail="Upstream AI service failed to respond.",
        ) from exc

    clean_answer = sanitize_agent_response(raw_result)
    return ChatResponse(answer=clean_answer)