"""
Ice/UHMWPE-Steel Friction Experiment Platform — Main Application
FastAPI entry point registering all routers and middleware.
"""

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

from models import init_db
from routers import auth, simulation, experiment, ai, pages

# Initialize app
app = FastAPI(
    title="冰/钢摩擦实验平台",
    description="Ice/UHMWPE-Steel Friction Experiment Platform — "
                "Virtual simulation, real experiment processing, AI assistant, "
                "and sensor tool integration.",
    version="2.0.0",
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files
app.mount("/static", StaticFiles(directory="static"), name="static")

# Register API routers
app.include_router(auth.router, prefix="/api/auth", tags=["用户认证"])
app.include_router(simulation.router, prefix="/api/simulation", tags=["虚拟模拟"])
app.include_router(experiment.router, prefix="/api/experiment", tags=["真实实验"])
app.include_router(ai.router, prefix="/api/ai", tags=["AI助手"])

# Register page routers
app.include_router(pages.router, tags=["页面"])


@app.on_event("startup")
async def startup():
    """Initialize database on startup."""
    init_db()


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Global exception handler — returns formatted error without stack traces."""
    return JSONResponse(
        status_code=500,
        content={
            "code": 500,
            "msg": f"服务器内部错误: {str(exc)}",
            "data": None,
        }
    )


@app.get("/")
async def root():
    """Redirect root to simulation page."""
    return RedirectResponse(url="/simulation")


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
