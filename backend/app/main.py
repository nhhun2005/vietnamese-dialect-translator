from contextlib import asynccontextmanager
from pathlib import Path

from anyio import CapacityLimiter
from anyio.to_thread import run_sync
from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser

from .audio import MAX_AUDIO_BYTES
from .errors import AnalysisError
from .pipeline import analyze, load_models, translate
from .schemas import DIALECT_NAMES, AnalysisResult, Translation, TranslationRequest

ENV_FILE = Path(__file__).resolve().parents[1] / ".env"
MAX_REQUEST_BYTES = MAX_AUDIO_BYTES + 16 * 1024


@asynccontextmanager
async def lifespan(app):
    load_dotenv(ENV_FILE)
    app.state.models = await run_sync(load_models)
    app.state.inference_slot = CapacityLimiter(1)
    yield


app = FastAPI(title="Dịch phương ngữ", lifespan=lifespan)


@app.exception_handler(AnalysisError)
async def analysis_error(_request, exc):
    return JSONResponse(
        status_code=exc.status,
        content={"detail": {"code": exc.code, "message": str(exc)}},
    )


@app.exception_handler(RequestValidationError)
async def request_validation_error(_request, _exc):
    return JSONResponse(
        status_code=422,
        content={
            "detail": {
                "code": "invalid_request",
                "message": "Dữ liệu gửi lên không hợp lệ.",
            },
        },
    )


@app.get("/api/health")
def health(request: Request):
    dependencies = request.app.state.models.health()
    ready = all(
        value == "available"
        for key, value in dependencies.items()
        if key != "translation"
    )
    return {"status": "ok" if ready else "degraded", "models": dependencies}


@app.get("/api/dialects")
def dialects():
    return [
        {"label": label, "display_name": name} for label, name in DIALECT_NAMES.items()
    ]


async def bounded_body(request):
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > MAX_REQUEST_BYTES:
            raise MultiPartException("request_too_large")
        yield chunk


@app.post(
    "/api/analyze",
    response_model=AnalysisResult,
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {
                "multipart/form-data": {
                    "schema": {
                        "type": "object",
                        "required": ["audio", "target_dialect"],
                        "properties": {
                            "audio": {"type": "string", "format": "binary"},
                            "target_dialect": {
                                "type": "string",
                                "enum": list(DIALECT_NAMES),
                            },
                        },
                    }
                }
            },
        },
    },
)
async def analyze_recording(request: Request):
    if (
        request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
        != "multipart/form-data"
    ):
        raise AnalysisError(415, "invalid_request", "Yêu cầu cần chứa bản ghi âm.")

    try:
        form = await MultiPartParser(
            request.headers,
            bounded_body(request),
            max_files=1,
            max_fields=1,
            max_part_size=1024,
        ).parse()
    except MultiPartException as exc:
        if exc.message == "request_too_large":
            raise AnalysisError(
                413, "audio_too_large", "Bản ghi vượt quá dung lượng cho phép."
            ) from exc
        raise AnalysisError(
            400, "invalid_request", "Không đọc được dữ liệu bản ghi."
        ) from exc

    try:
        target = form.get("target_dialect")
        if not isinstance(target, str) or target not in DIALECT_NAMES:
            raise AnalysisError(422, "invalid_dialect", "Phương ngữ đích không hợp lệ.")
        audio = form.get("audio")
        if not isinstance(audio, UploadFile) or not audio.size:
            raise AnalysisError(422, "invalid_audio", "Bản ghi âm trống hoặc bị thiếu.")
        if audio.size > MAX_AUDIO_BYTES:
            raise AnalysisError(
                413, "audio_too_large", "Bản ghi vượt quá dung lượng cho phép."
            )

        async with request.app.state.inference_slot:
            data = await audio.read()
            return await run_sync(analyze, data, target, request.app.state.models)
    finally:
        await form.close()


@app.post("/api/translate", response_model=Translation)
async def translate_transcript(request: Request, payload: TranslationRequest):
    return await run_sync(
        translate,
        payload.text,
        payload.source_dialect,
        payload.target_dialect,
        limiter=request.app.state.inference_slot,
    )
