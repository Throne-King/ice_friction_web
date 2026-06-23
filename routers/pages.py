"""
Page Router — Serves HTML templates for all frontend pages.
"""

import os
from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse
from jinja2 import Environment, FileSystemLoader, BaseLoader, TemplateNotFound
from config import SENSOR_TOOL_URL

router = APIRouter()

# Use absolute path for the templates directory
_TEMPLATE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "templates"))


class SimpleLoader(BaseLoader):
    """Simple template loader that reads files directly."""

    def get_source(self, environment, template):
        path = os.path.join(_TEMPLATE_DIR, template)
        if not os.path.isfile(path):
            raise TemplateNotFound(template)
        mtime = os.path.getmtime(path)
        with open(path, "r", encoding="utf-8") as f:
            source = f.read()
        return source, path, lambda: mtime == os.path.getmtime(path)


_env = Environment(
    loader=SimpleLoader(),
    autoescape=True,
    cache_size=0,
)


def render_page(name: str, context: dict = None) -> HTMLResponse:
    """Render a Jinja2 template and return HTMLResponse."""
    if context is None:
        context = {}
    template = _env.get_template(name)
    html = template.render(**context)
    return HTMLResponse(content=html)


@router.get("/login", response_class=HTMLResponse)
async def login_page(request: Request):
    return render_page("login.html", {"request": request})


@router.get("/register", response_class=HTMLResponse)
async def register_page(request: Request):
    return render_page("login.html", {"request": request, "mode": "register"})


@router.get("/simulation", response_class=HTMLResponse)
async def simulation_page(request: Request):
    return render_page("simulation.html", {"request": request})


@router.get("/experiment", response_class=HTMLResponse)
async def experiment_page(request: Request):
    return render_page("experiment.html", {"request": request})


@router.get("/ai-assistant", response_class=HTMLResponse)
async def ai_assistant_page(request: Request):
    return render_page("ai_assistant.html", {"request": request})


@router.get("/sensor-tool", response_class=HTMLResponse)
async def sensor_tool_page(request: Request):
    return render_page("sensor_tool.html", {
        "request": request,
        "sensor_tool_url": SENSOR_TOOL_URL,
    })
