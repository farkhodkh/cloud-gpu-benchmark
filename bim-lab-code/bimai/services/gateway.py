"""API-шлюз (gateway): единая точка входа для клиентов. Маршрутизирует запросы к сервисам и прокидывает
X-Request-ID. В продакшене эту роль часто играет Ingress/Envoy/Kong (плюс аутентификация, лимиты, TLS);
здесь — 60 строк на httpx, чтобы было видно, что внутри.

    RETRIEVAL_URL=http://retrieval:8001 PARSER_URL=http://parser:8002 DESIGN_URL=http://design:8003 \
        uvicorn bimai.services.gateway:app --port 8080
"""
from __future__ import annotations

from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

from .config import Settings
from .observability import current_request_id, metrics_middleware, metrics_response, setup_logging

ROUTES = {"/search": "retrieval", "/answer": "retrieval", "/parse": "parser", "/jobs": "design"}


def create_gateway(settings: Settings | None = None, *, transport: httpx.AsyncBaseTransport | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    setup_logging()
    clients: dict[str, httpx.AsyncClient] = {}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        for name, url in settings.upstreams.items():
            clients[name] = httpx.AsyncClient(base_url=url, timeout=60.0, transport=transport)
        yield
        for c in clients.values():
            await c.aclose()

    app = FastAPI(title="NormaBIM gateway", lifespan=lifespan)
    app.middleware("http")(metrics_middleware("gateway"))

    async def forward(request: Request, path: str) -> Response:
        prefix = "/" + path.split("/")[0]
        name = ROUTES.get(prefix)
        if name is None or name not in clients:
            return JSONResponse({"detail": f"маршрут {prefix} не настроен"}, status_code=404)
        r = await clients[name].request(request.method, "/" + path, content=await request.body(),
                                        params=request.query_params,
                                        headers={"content-type": request.headers.get("content-type", "application/json"),
                                                 "x-request-id": current_request_id()})
        return Response(r.content, status_code=r.status_code, media_type=r.headers.get("content-type"))

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "alive"}

    @app.get("/readyz")
    async def readyz() -> JSONResponse:
        state = {}
        for name, c in clients.items():
            try:
                state[name] = (await c.get("/readyz", timeout=3.0)).status_code == 200
            except httpx.HTTPError:
                state[name] = False
        ok = bool(state) and all(state.values())
        return JSONResponse({"ready": ok, "upstreams": state}, status_code=200 if ok else 503)

    @app.get("/metrics", include_in_schema=False)
    async def metrics():
        return metrics_response()

    @app.api_route("/{path:path}", methods=["GET", "POST"])
    async def proxy(path: str, request: Request) -> Response:
        return await forward(request, path)

    return app


def __getattr__(name: str):
    if name == "app":
        globals()["app"] = create_gateway()
        return globals()["app"]
    raise AttributeError(name)
