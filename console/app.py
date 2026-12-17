"""HTTP surface of the console: login, the fleet view and one coordinator run.

`/healthz` is open so the load balancer can check the target; everything under `/api` except the login
needs a valid session cookie.
"""

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel

from console.auth import Throttle, session_valid, sign_session, verify_password
from console.config import ConsoleConfig
from console.runs import Busy, RunLauncher, Unavailable

COOKIE = "medweave_session"
WEB = Path(__file__).resolve().parent / "web"


class Login(BaseModel):
    password: str


class StartRun(BaseModel):
    confirm: bool = False


def create_app(config: ConsoleConfig, read_fleet: Callable[[], dict[str, Any]], launcher: RunLauncher, throttle: Throttle | None = None) -> FastAPI:
    app = FastAPI(title="MedWeave console", docs_url=None, redoc_url=None, openapi_url=None)
    throttle = throttle or Throttle()

    def operator(request: Request) -> None:
        if not session_valid(config.session_secret, request.cookies.get(COOKIE), time.time(), config.session_seconds):
            raise HTTPException(401, "sign in first")

    @app.get("/healthz")
    def healthz() -> dict[str, bool]:
        return {"ok": True}

    @app.post("/api/login")
    def login(body: Login, response: Response) -> dict[str, bool]:
        if throttle.blocked():
            raise HTTPException(429, "too many failed attempts; wait a minute")
        if not verify_password(body.password, config.password_hash):
            throttle.failed()
            raise HTTPException(401, "wrong password")
        throttle.succeeded()
        response.set_cookie(COOKIE, sign_session(config.session_secret, time.time()), max_age=config.session_seconds,
                            httponly=True, secure=True, samesite="strict")  # fmt: skip
        return {"ok": True}

    @app.post("/api/logout")
    def logout(response: Response) -> dict[str, bool]:
        response.delete_cookie(COOKIE)
        return {"ok": True}

    @app.get("/api/session")
    def session(request: Request) -> dict[str, bool]:
        return {"authenticated": session_valid(config.session_secret, request.cookies.get(COOKIE), time.time(), config.session_seconds)}

    @app.get("/api/fleet", dependencies=[Depends(operator)])
    def fleet() -> dict[str, Any]:
        return read_fleet()

    @app.get("/api/run", dependencies=[Depends(operator)])
    def run_status() -> dict[str, Any]:
        return launcher.status()

    @app.post("/api/run/start", dependencies=[Depends(operator)])
    def run_start(body: StartRun) -> dict[str, str]:
        if not body.confirm:
            raise HTTPException(400, "starting a run moves training traffic between regions; send confirm=true")
        try:
            return {"run": launcher.start()}
        except (Busy, Unavailable) as refusal:
            raise HTTPException(409, str(refusal)) from refusal

    @app.post("/api/run/stop", dependencies=[Depends(operator)])
    def run_stop() -> dict[str, bool]:
        try:
            launcher.stop()
        except RuntimeError as failure:
            raise HTTPException(409, str(failure)) from failure
        return {"ok": True}

    @app.get("/")
    def page() -> FileResponse:
        return FileResponse(WEB / "index.html", headers={"Cache-Control": "no-cache"})

    return app
