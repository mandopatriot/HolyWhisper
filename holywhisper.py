"""
HolyWhisper - Enterprise Transcription Service
Main entry point for the HolyWhisper FastAPI application.

Spawn-safety: ``multiprocessing`` ``spawn`` re-imports this file as
``__mp_main__`` before an isolated worker target runs. The guarded block below
must not execute in that path, or the main ``torch`` stack lands in the child
``sys.modules`` before the worker sets itself up.
"""

import importlib
import signal
import sys

if __name__ == "__main__":
    # In a container this is process 1, which ignores a signal without a handler, and Docker then kills it after 10 s.
    # uvicorn sets its own handler once the imports are through.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    early_port = importlib.import_module("modules.early_port")  # nothing else of the server's yet
    _SOCKETS = early_port.open_port()

# Spawn bootstrap re-imports this file as __mp_main__; skip app imports there.
if __name__ != "__mp_main__":
    import functools
    import logging
    import os
    import time
    from contextlib import asynccontextmanager
    from typing import AsyncGenerator, Awaitable, Callable
    from urllib.parse import quote

    from fastapi import FastAPI, Request, Response
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.openapi.docs import get_swagger_ui_html
    from fastapi.responses import HTMLResponse
    from fastapi.staticfiles import StaticFiles
    from starlette.datastructures import QueryParams

    from modules.api.routes import asr as routes_asr
    from modules.api.routes import detect as routes_detect
    from modules.api.routes import system as routes_system
    from modules.api.support import clean_stop, limits, request_utils, security, temp_space

    # CRITICAL: Bootstrap hardware path before ANY other first-party imports
    from modules.core import bootstrap, config, job_temp, logging_setup, model_provisioning, temp_sweep, utils
    from modules.inference.runtime import model_manager

    # Initialize global logger
    logger = logging.getLogger(__name__)

    def _warm_up_torch_stack() -> None:
        """Import torch/torchvision once, single-threaded, before any request thread does.

        UVR preprocessing hot-reloads onnxruntime's sys.modules entry per-request
        (see modules/inference/pipeline/openvino_resolver.py); torch/torchvision's
        own first import racing with that reload from a request-handling thread
        has been observed to leave torchvision partially initialized ("operator
        torchvision::nms does not exist" / circular-import errors). Importing them
        here removes the race by ensuring the first import always happens before
        the server accepts any requests.

        Always attempted regardless of ENABLE_VOCAL_SEPARATION: a request can
        activate vocal isolation per-call via `clean_audio=true` even when the
        global default is off (see asr.py's `_apply_prompt_and_format_flags`),
        which would otherwise hit the exact same unprotected first-import race
        this warm-up exists to prevent.
        """
        try:
            torch = importlib.import_module("torch")
            torchvision = importlib.import_module("torchvision")
        except ImportError:
            logger.debug("[Startup] torch/torchvision not installed; skipping warm-up.")
            return
        except (RuntimeError, AttributeError, OSError) as exc:
            # A broken/partial torch install (e.g. mismatched CUDA build, corrupted
            # wheel, or a shared-library load failure surfacing as OSError) can raise
            # these instead of ImportError. Warm-up is a best-effort optimization, not
            # a hard dependency -- log and let startup continue rather than crash the
            # whole app over it.
            logger.warning("[Startup] torch/torchvision warm-up failed; continuing without it: %s", exc)
            return
        logger.debug("[Startup] Warmed up torch %s / torchvision %s", torch.__version__, torchvision.__version__)

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI) -> AsyncGenerator[None, None]:
        """Manage application startup and shutdown lifecycle hooks."""
        _warm_up_torch_stack()
        job_temp.log_temp_dir(config.TEMP_DIR)
        # A tmpfs mounted at TEMP_DIR is the container's own and no request runs yet, so all of
        # it goes. A plain folder may be shared with another instance: it keeps the age guard.
        age = job_temp.startup_sweep_age(config.TEMP_DIR, temp_sweep.MAX_AGE_SEC)
        temp_sweep.sweep(temp_sweep.with_stems(config.TEMP_DIR), max_age_sec=age)
        temp_sweep.sweep(temp_sweep.with_stems(config.PERSISTENT_TEMP_DIR))
        job_temp.sweep_job_dirs(config.PERSISTENT_DIR)
        model_manager.init_pool()

        # Models are not baked into the image; fetch them into the persistent cache
        # volume in the background so the server binds immediately. Tasks submitted
        # before this finishes wait in the scheduler queue rather than failing.
        if not getattr(fastapi_app.state, "testing", False):
            model_provisioning.start_background_provisioning(config)

        # Dynamic import to break cyclic dependency
        telemetry = importlib.import_module("modules.monitoring.telemetry")
        if not getattr(fastapi_app.state, "testing", False):
            telemetry.start_telemetry_loop()

        yield
        # Cleanup on shutdown if needed

    def sanitize_query_params(query_params: QueryParams | None) -> str:
        """Sanitize query parameters for safe logging."""
        if not query_params:
            return ""

        safe_fields = {"beam_size", "task", "language", "vad_filter", "word_timestamps", "clean_audio"}
        items = []
        for k, v in query_params.multi_items():
            if k.lower() in safe_fields:
                items.append(f"{quote(k)}={quote(v)}")
        return "&".join(items)

    def _optional_request_log_suffixes(request: Request) -> tuple[str, str, str]:
        """Build the optional ' | Body:'/' | Params:'/' | Content-Type:' log
        suffixes, each empty when the corresponding header/query data is absent."""
        content_length = request_utils.shown(request.headers.get("content-length", "0"))
        body_log = f" | Body: {content_length} bytes" if content_length != "0" else ""
        query_str = sanitize_query_params(request.query_params)
        params_log = f" | Params: {request_utils.shown(query_str)}" if query_str else ""
        content_type = request_utils.shown(request.headers.get("content-type", ""))
        ct_log = f" | Content-Type: {content_type}" if content_type else ""
        return body_log, params_log, ct_log

    def _client(request: Request) -> str:
        """Who asked, for the log. A proxy adds the header, but any client can send one of its own, of any length."""
        return request_utils.shown(request.headers.get("X-Forwarded-For", request.client.host if request.client else "127.0.0.1"))

    def _log_request_start(request: Request) -> Callable[..., None]:
        """Log the incoming request line and return the log function used
        (debug for noisy health-check paths, info otherwise) so the completion
        log below is logged at the same level."""
        body_log, params_log, ct_log = _optional_request_log_suffixes(request)

        log_func = logger.debug if request.url.path in ("/status", "/health", "/metrics", "/") else logger.info
        path = request_utils.shown(request.url.path)
        log_func(">>> %s %s [Source: %s]%s%s%s", request.method, path, _client(request), body_log, params_log, ct_log)
        return log_func

    @functools.lru_cache(maxsize=256)
    def _log_refused_poll(client: str, path: str, status_code: int) -> None:
        """Once per client: a dashboard without its key asks every 2 seconds."""
        logger.info("Refused: %s [%d] [Source: %s]. Only the first is shown, unless DEBUG is on.", path, status_code, client)

    def _log_request_complete(request: Request, response: Response | None, log_func: Callable[..., None]) -> None:
        """Log the completion line using the log function chosen at request start."""
        duration = time.time() - request.state.start_time
        status_code = response.status_code if response is not None else 500
        log_func(
            "<<< %s %s [%d] | Latency: %s",
            request.method,
            request_utils.shown(request.url.path),
            status_code,
            utils.format_duration(duration),
        )
        if log_func == logger.debug and status_code in (401, 403):
            _log_refused_poll(_client(request), request.url.path, status_code)

    def _configure_cors(fastapi_app: FastAPI) -> None:
        """Add the CORS middleware only when origins are explicitly configured."""
        cors_origins = security.get_cors_origins()
        if cors_origins:
            fastapi_app.add_middleware(
                CORSMiddleware,
                allow_origins=cors_origins,
                allow_credentials=False,
                allow_methods=["*"],
                allow_headers=["*"],
            )

    def _register_request_lifecycle_middleware(fastapi_app: FastAPI) -> None:
        """Configure Request Lifecycle Logging & Storage Hygiene Middleware."""

        @fastapi_app.middleware("http")
        async def request_lifecycle_middleware(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
            request.state.start_time = time.time()
            log_func = _log_request_start(request)

            # Scope tracked files per request using a contextvar and request.state
            tracked_list = utils.RequestFileList()
            token = utils.REQUEST_TRACKED_FILES_VAR.set(tracked_list)
            request.state.tracked_files = tracked_list

            response = None
            try:
                auth_response = security.api_key_rejection_response(request)
                response = auth_response if auth_response is not None else await call_next(request)
            finally:
                # Off the event loop: a remove still hung past the route's 30 s cap must not stall the API here.
                await request_utils.finish_request_cleanup(request, token, lambda: _log_request_complete(request, response, log_func))

            return response

    def _render_swagger_html(fastapi_app: FastAPI) -> str:
        """Render the Swagger UI page from the bundled assets and add the theme.

        Every image copies the Swagger UI files into static/ (the Dockerfile's base stage), so the page
        never falls back to a CDN: the browser makes no outside requests for /docs.
        """
        res = get_swagger_ui_html(
            openapi_url=fastapi_app.openapi_url or "",
            title=fastapi_app.title + " - Swagger UI",
            swagger_js_url="/static/swagger-ui-bundle.js",
            swagger_css_url="/static/swagger-ui.css",
            swagger_favicon_url="/static/favicon.png",
        )
        html = bytes(res.body).decode("utf-8")
        if os.path.exists("static/swagger-theme.css"):
            theme_link = '<link rel="stylesheet" type="text/css" href="/static/swagger-theme.css">'
            html = html.replace("</head>", f"  {theme_link}\n</head>")
        return html

    def _register_swagger_docs(fastapi_app: FastAPI) -> None:
        """Custom Swagger Endpoint for themed documentation."""

        @fastapi_app.get("/docs", include_in_schema=False)
        async def custom_swagger_ui_html() -> HTMLResponse:
            return HTMLResponse(content=_render_swagger_html(fastapi_app))

    def create_app(testing: bool = False) -> FastAPI:
        """Enterprise FastAPI Factory."""
        logging_setup.setup_logging()
        logging_setup.log_banner()
        utils.cleanup_old_logs(config.LOG_DIR, days=config.LOG_RETENTION_DAYS)
        logger.debug("Using bootstrap configuration: %s", bootstrap)

        if config.VERIFY_RUNTIME:
            verify_runtime_integrity()

        fastapi_app = FastAPI(
            title="HolyWhisper API",
            description="Enterprise-grade Whisper Automatic Speech Recognition web service",
            version=config.VERSION,
            lifespan=lifespan,
            docs_url=None,  # Disabled native docs to override with customized Swagger
            redoc_url=None,
            form_limits=limits.FORM_LIMITS,
        )

        fastapi_app.state.testing = testing

        limits.add_to(fastapi_app)
        _configure_cors(fastapi_app)
        if not testing:
            security.log_unauthenticated_exposure_warning()
        _register_request_lifecycle_middleware(fastapi_app)
        temp_space.answer_for_uploads(fastapi_app)

        # Mount static assets
        fastapi_app.mount("/static", StaticFiles(directory="static"), name="static")

        _register_swagger_docs(fastapi_app)

        # Register API Routers
        fastapi_app.include_router(routes_system.router)
        fastapi_app.include_router(routes_asr.router)
        fastapi_app.include_router(routes_detect.router)

        return fastapi_app

    def verify_runtime_integrity() -> None:
        """Safety check for critical AI backends."""
        try:
            ort = importlib.import_module("onnxruntime")
            logger.info("[System] Runtime: ONNX %s | Providers: %s", ort.__version__, ort.get_available_providers())
        except (ImportError, AttributeError):
            logger.warning("[System] ONNX Runtime not detected - Check hardware path patching!")

    app = create_app()

    if __name__ == "__main__":
        clean_stop.serve(app, host=config.HOST, port=early_port.PORT, sockets=_SOCKETS)
