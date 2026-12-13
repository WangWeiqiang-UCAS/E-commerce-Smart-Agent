# app/main.py
import asyncio
from contextlib import asynccontextmanager, suppress

from fastapi import FastAPI
from fastapi.responses import PlainTextResponse
from fastapi.middleware.cors import CORSMiddleware
from langgraph.checkpoint.redis import AsyncRedisSaver
from app.api.v1.chat import router as chat_router
from app.api.v1.auth import router as auth_router  # v4.0 新增
from app.core.config import settings
from app.core.tracing import TraceIdMiddleware
from app.core.telemetry import configure_telemetry
from app.core.metrics import render_prometheus
from app.core.database import init_db
from app.graph.workflow import compile_app_graph
import app.graph.workflow as workflow_module
from app.api.v1.admin import router as admin_router
from app.services.handoff import expire_waiting_threads

@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_db()
    async with AsyncRedisSaver.from_conn_string(settings.REDIS_URL) as saver:
        workflow_module.app_graph = compile_app_graph(saver)
        expiry_task = asyncio.create_task(expire_waiting_threads())
        try:
            yield
        finally:
            expiry_task.cancel()
            with suppress(asyncio.CancelledError):
                await expiry_task
            workflow_module.app_graph = None


app = FastAPI(
    title=settings.PROJECT_NAME,
    version="4.0.0",
    description="全栈·沉浸式人机协作系统 (The Immersive System) - v4.0",
    lifespan=lifespan,
)

# 1. 配置跨域
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(TraceIdMiddleware)
configure_telemetry(app)

# 2. 注册路由
app.include_router(auth_router, prefix=settings.API_V1_STR, tags=["Auth"])  # v4.0 新增
app.include_router(chat_router, prefix=settings.API_V1_STR, tags=["Chat"])
app.include_router(admin_router, prefix=settings.API_V1_STR, tags=["Admin"])


@app.get("/health")
async def health_check():
    return {
        "status": "healthy", 
        "version": "v4.0",
        "features": [
            "用户登录认证", 
            "多租户数据隔离",
            "导购/订单/政策/售后子图",
            "订单查询",
            "政策咨询",
            "退款预览确认交接",
            "人工会话工作台",
            "实时状态同步",
            "管理端只读会话审计"
        ]
    }


@app.get("/metrics", include_in_schema=False)
async def metrics() -> PlainTextResponse:
    return PlainTextResponse(render_prometheus(), media_type="text/plain; version=0.0.4; charset=utf-8")
