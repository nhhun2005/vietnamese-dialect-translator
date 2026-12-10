from importlib import import_module
from os import getenv
from pathlib import Path

from .audio import SAMPLE_RATE


def load_transcriber():
    """Load a configured callable (mono float32 waveform, sample rate) -> str."""
    entry = getenv("DIALECT_STT", "").strip()
    if not entry:
        return None
    if entry == "phowhisper":
        return load_phowhisper()
    module, separator, name = entry.partition(":")
    if not separator or not module or not name:
        raise ValueError("DIALECT_STT must use phowhisper or module:function")
    transcribe = getattr(import_module(module), name)
    if not callable(transcribe):
        raise TypeError("DIALECT_STT must refer to a callable")
    return transcribe


def load_phowhisper():
    from openvino_genai import WhisperPipeline

    configured = getenv("PHOWHISPER_MODEL_DIR", "").strip()
    if not configured:
        raise ValueError("PHOWHISPER_MODEL_DIR must point to a local OpenVINO model")
    model_dir = Path(configured).expanduser()
    if not model_dir.is_absolute():
        model_dir = Path(__file__).resolve().parents[1] / model_dir
    if not model_dir.is_dir():
        raise FileNotFoundError("PhoWhisper model directory is missing")
    pipeline = WhisperPipeline(str(model_dir), "CPU", INFERENCE_NUM_THREADS=4)

    def transcribe(waveform, sample_rate):
        if sample_rate != SAMPLE_RATE:
            raise ValueError("PhoWhisper requires mono 16 kHz audio")
        result = pipeline.generate(
            waveform.tolist(), language="<|vi|>", task="transcribe"
        )
        return result.texts[0] if result.texts else ""

    return transcribe
