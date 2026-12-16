"""FastAPI entry point for BDS-XD Forecast Web Application."""

import asyncio
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.config import FRONTEND_DIR
from app.database import init_schema
from app.routers import backtest, dashboard, news, stocks, sync
from app.services.scheduler import auto_sync_loop


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_schema()
    task = asyncio.create_task(auto_sync_loop())
    try:
        yield
    finally:
        task.cancel()


app = FastAPI(
    title="BDS-XD Forecast API",
    description="Hệ thống Dự báo Xu hướng Cổ phiếu BĐS – Xây dựng (RandomForest D4 & Supervised NLP)",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def no_cache_static_assets(request: Request, call_next):
    response = await call_next(request)
    if request.url.path.startswith("/js/") or request.url.path.startswith("/css/"):
        response.headers["Cache-Control"] = "no-store"
    return response


@app.get("/healthz")
def healthz():
    return {"status": "ok"}


app.include_router(dashboard.router)
app.include_router(stocks.router)
app.include_router(news.router)
app.include_router(backtest.router)
app.include_router(sync.router)

app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
