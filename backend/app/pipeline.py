import sys
from collections.abc import Callable
from dataclasses import dataclass
from logging import getLogger
from math import isclose

from . import translation
from .audio import SAMPLE_RATE, decode_audio
from .audio_models import MODELS, load_audio_classifier, load_gate
from .dialect_decision import decide_dialect
from .errors import AnalysisError
from .schemas import DIALECT_NAMES, AnalysisResult, Dialect, Prediction
from .speech_to_text import load_transcriber

logger = getLogger(__name__)


@dataclass
class Models:
    negative_gate: Callable | None = None
    audio_classification: Callable | None = None
    speech_to_text: Callable | None = None
    text_classification: Callable | None = None

    def health(self):
        return {
            "negative_gate": "available" if self.negative_gate else "unavailable",
            "audio_classification": "available"
            if self.audio_classification
            else "unavailable",
            "speech_to_text": "available" if self.speech_to_text else "unavailable",
            "text_classification": "available"
            if self.text_classification
            else "unavailable",
            "translation": "available"
            if translation.MODEL_AVAILABLE
            else "model_unavailable",
        }


def load_text_classifier():
    from models.text_classification.dialect_inference import load_predictor

    # The joblib checkpoint refers to its transformer by the exported module name.
    sys.path.insert(0, str(MODELS / "text_classification"))
    try:
        predictor = load_predictor()
    finally:
        sys.path.pop(0)
    return predictor.predict_probabilities


def load_models() -> Models:
    models = Models()
    for name, load in (
        ("negative_gate", load_gate),
        ("audio_classification", load_audio_classifier),
        ("speech_to_text", load_transcriber),
        ("text_classification", load_text_classifier),
    ):
        try:
            setattr(models, name, load())
        except Exception as exc:  # noqa: BLE001
            logger.error(
                "Model dependency unavailable: %s (%s)", name, type(exc).__name__
            )
    return models


def require(model, label):
    if model is None:
        raise AnalysisError(503, "missing_model_dependency", f"{label} chưa sẵn sàng.")
    return model


def infer(code, message, predict, *args):
    try:
        return predict(*args)
    except AnalysisError:
        raise
    except Exception as exc:
        logger.error("Inference stage failed: %s (%s)", code, type(exc).__name__)
        raise AnalysisError(500, code, message) from exc


def checked_predictions(predict, value):
    rows = [Prediction.model_validate(row) for row in predict(value)]
    probabilities = [row.probability for row in rows]
    if (
        len(rows) != len(DIALECT_NAMES)
        or {row.label for row in rows} != DIALECT_NAMES.keys()
        or probabilities != sorted(probabilities, reverse=True)
        or not isclose(sum(probabilities), 1.0, rel_tol=0, abs_tol=1e-5)
    ):
        raise ValueError("Invalid dialect probability distribution")
    return rows


def transcript_from(transcribe, wave):
    text = transcribe(wave, SAMPLE_RATE)
    if not isinstance(text, str) or not text.strip() or len(text) > 20_000:
        raise ValueError("Invalid Speech-to-Text response")
    return text.strip()


def analyze(data: bytes, target: Dialect, models: Models) -> AnalysisResult:
    wave = decode_audio(data)
    gate = require(models.negative_gate, "Bộ lọc âm thanh")
    admitted = infer(
        "model_inference_failed", "Không chạy được bộ lọc âm thanh.", gate, wave
    )

    classify_audio = require(models.audio_classification, "Model phân loại giọng nói")
    transcribe = require(models.speech_to_text, "Speech-to-Text")
    classify_text = require(models.text_classification, "Model phân loại văn bản")
    audio = infer(
        "model_inference_failed",
        "Không phân loại được giọng nói.",
        checked_predictions,
        classify_audio,
        admitted,
    )
    transcript = infer(
        "speech_to_text_failed",
        "Không chép lời được bản ghi.",
        transcript_from,
        transcribe,
        wave,
    )
    text = infer(
        "model_inference_failed",
        "Không phân loại được bản chép lời.",
        checked_predictions,
        classify_text,
        transcript,
    )
    source = decide_dialect(audio, text)
    return AnalysisResult(
        detected_dialect=source,
        target_dialect=target,
        transcript=transcript,
        audio_predictions=audio,
        text_predictions=text,
        translation=translate(transcript, source, target),
    )


def translate(text, source, target):
    return infer(
        "model_inference_failed",
        "Không tạo được bản dịch.",
        translation.translate,
        text,
        source,
        target,
    )
