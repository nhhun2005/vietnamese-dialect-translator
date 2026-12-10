import asyncio
import io
import wave
from unittest.mock import Mock

import av
import numpy as np
import pytest
from fastapi import Request
from fastapi.testclient import TestClient

from app import main
from app.audio import SAMPLE_RATE, decode_audio
from app.errors import AnalysisError
from app.pipeline import Models, load_text_classifier
from app.schemas import DIALECT_NAMES
from app.speech_to_text import load_transcriber


def recording(seconds=6, rate=SAMPLE_RATE):
    time = np.arange(seconds * rate) / rate
    return np.asarray(4_000 * np.sin(2 * np.pi * 240 * time), dtype="<i2")


@pytest.fixture
def wav_data():
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as file:
        file.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
        file.writeframes(recording().tobytes())
    return buffer.getvalue()


@pytest.fixture
def models():
    def six_with_top(top):
        labels = [top, *(label for label in DIALECT_NAMES if label != top)]
        return [
            {"label": label, "probability": p}
            for label, p in zip(
                labels,
                (0.55, 0.20, 0.10, 0.07, 0.05, 0.03),
                strict=True,
            )
        ]

    return Models(
        negative_gate=Mock(return_value=[("window", SAMPLE_RATE)]),
        audio_classification=Mock(return_value=six_with_top("Thanh Hoa")),
        speech_to_text=Mock(return_value="Răng mi chưa về nhà rứa?"),
        text_classification=Mock(return_value=six_with_top("Nghe An")),
    )


@pytest.fixture
def client(monkeypatch, models):
    monkeypatch.setattr(main, "load_models", lambda: models)
    with TestClient(main.app) as client:
        yield client


def submit(client, data, target="Da Nang"):
    # The decoder should ignore both this MIME type and the invented extension.
    return client.post(
        "/api/analyze",
        files={"audio": ("clip.fake", data, "text/plain")},
        data={"target_dialect": target},
    )


@pytest.mark.parametrize(
    ("container", "codec"),
    [
        ("webm", "libopus"),
        ("ogg", "libopus"),
        ("mp4", "aac"),
        ("mp3", "libmp3lame"),
        ("flac", "flac"),
    ],
)
def test_decode_audio_formats(container, codec):
    buffer = io.BytesIO()
    rate = 48_000
    with av.open(buffer, mode="w", format=container) as output:
        stream = output.add_stream(codec, rate=rate)
        stream.layout = "mono"
        tone = recording(rate=rate)
        for block in np.array_split(tone, 60):
            frame = av.AudioFrame.from_ndarray(
                block[None, :], format="s16", layout="mono"
            )
            frame.sample_rate = rate
            for packet in stream.encode(frame):
                output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)
    decoded = decode_audio(buffer.getvalue())
    assert decoded.dtype == np.float32
    assert decoded.ndim == 1
    assert abs(len(decoded) / SAMPLE_RATE - 6) < 0.1


def test_success_uses_audio_top_one_and_preserves_text(client, models, wav_data):
    response = submit(client, wav_data)
    assert response.status_code == 200
    data = response.json()
    assert data["detected_dialect"] == "Thanh Hoa"
    assert data["target_dialect"] == "Da Nang"
    assert data["transcript"] == "Răng mi chưa về nhà rứa?"
    assert data["translation"] == {"status": "model_unavailable", "text": None}
    for rows in (data["audio_predictions"], data["text_predictions"]):
        assert len(rows) == 6
        assert {row["label"] for row in rows} == DIALECT_NAMES.keys()
        assert sum(row["probability"] for row in rows) == pytest.approx(1)
    models.text_classification.assert_called_once_with(data["transcript"])
    assert models.speech_to_text.call_args.args[0].shape == (6 * SAMPLE_RATE,)
    assert models.speech_to_text.call_args.args[1] == SAMPLE_RATE


def test_gate_rejection_short_circuits(client, models, wav_data):
    models.negative_gate.side_effect = AnalysisError(
        422, "gate_rejected", "Audio rejected."
    )
    response = submit(client, wav_data)
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "gate_rejected"
    models.audio_classification.assert_not_called()
    models.speech_to_text.assert_not_called()
    models.text_classification.assert_not_called()


@pytest.mark.parametrize(
    ("data", "status", "code"),
    [
        (b"", 422, "invalid_audio"),
        (b"not audio", 415, "unsupported_audio"),
        (b"RIFF1234WAVE", 422, "decode_failed"),
    ],
)
def test_invalid_audio_does_not_reach_models(client, models, data, status, code):
    response = submit(client, data)
    assert response.status_code == status
    assert response.json()["detail"]["code"] == code
    models.negative_gate.assert_not_called()


def test_target_and_health(client, wav_data, models):
    response = submit(client, wav_data, "unknown")
    assert response.status_code == 422
    models.negative_gate.assert_not_called()
    assert client.get("/api/dialects").json() == [
        {"label": label, "display_name": name} for label, name in DIALECT_NAMES.items()
    ]
    models.speech_to_text = None
    health = client.get("/api/health").json()
    assert health["status"] == "degraded"
    assert health["models"]["speech_to_text"] == "unavailable"
    assert health["models"]["translation"] == "model_unavailable"
    response = submit(client, wav_data)
    assert response.status_code == 503
    assert response.json()["detail"]["code"] == "missing_model_dependency"


def test_recognizer_failure_is_redacted(client, models, wav_data):
    models.speech_to_text.side_effect = RuntimeError("private input")
    response = submit(client, wav_data)
    assert response.status_code == 500
    assert response.json()["detail"]["code"] == "speech_to_text_failed"
    assert "private input" not in response.text
    models.text_classification.assert_not_called()


def test_malformed_distribution_reports_inference_failure(client, models, wav_data):
    models.audio_classification.return_value[0]["probability"] = 0.8
    response = submit(client, wav_data)
    assert response.status_code == 500
    assert response.json()["detail"]["code"] == "model_inference_failed"
    models.speech_to_text.assert_not_called()


def test_target_change_only_translates(client, models):
    response = client.post(
        "/api/translate",
        json={
            "source_dialect": "Thanh Hoa",
            "target_dialect": "Hue",
            "text": "Răng mi chưa về nhà rứa?",
        },
    )
    assert response.json() == {"status": "model_unavailable", "text": None}
    models.negative_gate.assert_not_called()
    models.audio_classification.assert_not_called()
    models.speech_to_text.assert_not_called()
    models.text_classification.assert_not_called()


def test_real_text_artifact():
    predictions = load_text_classifier()("Răng mi chưa về nhà rứa?")
    assert {row["label"] for row in predictions} == DIALECT_NAMES.keys()
    scores = [row["probability"] for row in predictions]
    assert all(0 <= score <= 1 for score in scores)
    assert scores == sorted(scores, reverse=True)
    assert sum(scores) == pytest.approx(1)


def test_configured_speech_to_text(monkeypatch):
    monkeypatch.delenv("DIALECT_STT", raising=False)
    assert load_transcriber() is None
    monkeypatch.setenv("DIALECT_STT", "unittest.mock:Mock")
    assert load_transcriber() is Mock
    monkeypatch.setenv("DIALECT_STT", "invalid")
    with pytest.raises(ValueError, match="module:function"):
        load_transcriber()


def test_upload_spool_closes_on_success_and_rejection(client, wav_data, monkeypatch):
    from starlette import formparsers

    original = formparsers.SpooledTemporaryFile
    files = []

    def observe(*args, **kwargs):
        file = original(*args, **kwargs)
        files.append(file)
        return file

    monkeypatch.setattr(formparsers, "SpooledTemporaryFile", observe)
    monkeypatch.setattr(formparsers.MultiPartParser, "spool_max_size", 256)
    assert submit(client, wav_data).status_code == 200
    assert submit(client, wav_data, "unknown").status_code == 422
    assert len(files) == 2
    assert all(file.closed for file in files)


def test_streaming_body_limit_closes_partial_upload(monkeypatch):
    from starlette import formparsers

    original = formparsers.SpooledTemporaryFile
    files = []

    def observe(*args, **kwargs):
        file = original(*args, **kwargs)
        files.append(file)
        return file

    monkeypatch.setattr(formparsers, "SpooledTemporaryFile", observe)
    monkeypatch.setattr(main, "MAX_REQUEST_BYTES", 512)
    body = iter(
        [
            b'--sample\r\nContent-Disposition: form-data; name="audio"; filename="x"\r\n\r\n'
            + 256 * b"x",
            256 * b"x",
        ]
    )

    async def receive():
        return {"type": "http.request", "body": next(body), "more_body": True}

    request = Request(
        {
            "type": "http",
            "headers": [(b"content-type", b"multipart/form-data; boundary=sample")],
        },
        receive,
    )
    with pytest.raises(AnalysisError) as error:
        asyncio.run(main.analyze_recording(request))
    assert error.value.status == 413
    assert error.value.code == "audio_too_large"
    assert len(files) == 1 and files[0].closed


@pytest.mark.parametrize("override", [False, True])
def test_lifespan_loads_dotenv_before_speech_to_text(tmp_path, monkeypatch, override):
    config = tmp_path / ".env"
    config.write_text("DIALECT_STT=unittest.mock:Mock\n", encoding="utf-8")
    monkeypatch.setattr(main, "ENV_FILE", config, raising=False)
    monkeypatch.setenv("DIALECT_STT", "unittest.mock:MagicMock")
    if not override:
        monkeypatch.delenv("DIALECT_STT")
    monkeypatch.setattr(
        main, "load_models", lambda: Models(speech_to_text=load_transcriber())
    )

    with TestClient(main.app) as client:
        assert (
            client.get("/api/health").json()["models"]["speech_to_text"] == "available"
        )
        assert main.app.state.models.speech_to_text.__name__ == (
            "MagicMock" if override else "Mock"
        )
