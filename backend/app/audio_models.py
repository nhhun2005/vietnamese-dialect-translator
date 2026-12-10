"""Local inference adapters for the frozen audio exports.

The handoff wrappers guard Colab-only operations. This module ports the loader
paths for the shipped checkpoints and reuses the exported scoring and labels.
"""

import json
import math
from importlib.metadata import version
from pathlib import Path

import numpy as np

from .audio import SAMPLE_RATE
from .errors import AnalysisError

MODELS = Path(__file__).resolve().parents[1] / "models"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_frozen_gate(directory, encoder_path, checkpoint_sha, device):
    import torch
    from safetensors.torch import load_file
    from transformers import AutoFeatureExtractor, WhisperModel

    from models.audio_classification.src.handoff_package import file_sha
    from models.negative_class_filter.src.negative_gate_evaluation import FrozenGate

    class LocalFrozenGate(FrozenGate):
        def __init__(self):
            self.device = device
            self.encoder_precision = (
                "float16_autocast" if device == "cuda" else "float32"
            )
            self.sha = checkpoint_sha
            self.normalization_sha = file_sha(directory / "normalization.npz")
            self.model = (
                WhisperModel.from_pretrained(
                    encoder_path,
                    local_files_only=True,
                )
                .get_encoder()
                .eval()
                .to(device)
            )
            self.model.requires_grad_(False)
            self.processor = AutoFeatureExtractor.from_pretrained(
                encoder_path, local_files_only=True
            )
            with np.load(directory / "normalization.npz", allow_pickle=False) as norm:
                mean, std = norm["mean"], norm["std"]
            if (
                mean.shape != (512,)
                or std.shape != mean.shape
                or not (
                    np.isfinite(mean).all()
                    and np.isfinite(std).all()
                    and (std > 0).all()
                )
            ):
                raise ValueError("Invalid gate normalization")
            self.mean = torch.as_tensor(mean, dtype=torch.float32, device=device)
            self.std = torch.as_tensor(std, dtype=torch.float32, device=device)
            self.head = (
                torch.nn.Sequential(
                    torch.nn.Linear(512, 128),
                    torch.nn.ReLU(),
                    torch.nn.Dropout(0.2),
                    torch.nn.Linear(128, 2),
                )
                .to(device)
                .eval()
            )
            self.head.load_state_dict(
                load_file(str(directory / "best.safetensors")), strict=True
            )

    return LocalFrozenGate()


def load_gate():
    import torch

    cpu_threads = min(2, torch.get_num_threads())
    from silero_vad import get_speech_timestamps, load_silero_vad

    from models.audio_classification.src.handoff_package import file_sha
    from models.audio_classification.src.recording_demo import (
        BATCH_SECONDS,
        WINDOW_SECONDS,
    )
    from models.negative_class_filter.src.negative_gate import fingerprint

    root = MODELS / "negative_class_filter"
    for name, digest in read_json(root / "PACKAGE_SHA256.json").items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or file_sha(path) != digest:
            raise ValueError("Gate package checksum mismatch")

    directory = root / "gate"
    config = read_json(directory / "config.json")
    status = read_json(directory / "status.json")
    policy = read_json(directory / "threshold_lock.json")
    checkpoint_sha = file_sha(directory / "best.safetensors")
    if (
        checkpoint_sha != status["best_sha256"]
        or status["state"] != "completed_validation_only"
        or fingerprint(config) != status["config_hash"]
        or read_json(directory / "evaluation_status.json")["state"] != "completed"
        or read_json(directory / "test_report.json")["threshold_lock_hash"]
        != fingerprint(policy)
    ):
        raise ValueError("VI/NEG evaluation lock mismatch")

    encoder_path = (
        root / "hf_cache" / ("models--" + config["model_id"].replace("/", "--"))
    )
    encoder_path = encoder_path / "snapshots" / config["model_revision"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gate = load_frozen_gate(directory, encoder_path, checkpoint_sha, device).for_demo(
        policy
    )
    audio_config = read_json(
        MODELS / "audio_classification" / "configs/reject_v2.json"
    )["audio"]
    if version("silero-vad") != audio_config["vad_package_version"]:
        raise RuntimeError("VAD package version mismatch")
    vad = load_silero_vad(onnx=False)
    if device == "cpu":
        # Silero sets the process-wide PyTorch thread count to one on import.
        torch.set_num_threads(cpu_threads)

    def admit(wave):
        speech = get_speech_timestamps(
            torch.from_numpy(wave), vad, sampling_rate=SAMPLE_RATE
        )
        window_size = WINDOW_SECONDS * SAMPLE_RATE
        batch_size = BATCH_SECONDS * SAMPLE_RATE
        minimum_speech = audio_config["min_speech_seconds"] * SAMPLE_RATE
        admitted = []
        had_speech = False
        for batch_start in range(0, len(wave), batch_size):
            batch_end = min(batch_start + batch_size, len(wave))
            windows = []
            for start in range(batch_start, batch_end, window_size):
                end = min(start + window_size, batch_end)
                overlaps = [
                    (max(start, span["start"]), min(end, span["end"]))
                    for span in speech
                    if span["start"] < end and span["end"] > start
                ]
                voiced = sum(right - left for left, right in overlaps)
                if voiced >= minimum_speech:
                    windows.append((wave[overlaps[0][0] : overlaps[-1][1]], voiced))

            if not windows:
                continue
            had_speech = True
            scores = gate.predict_windows([crop for crop, _ in windows])
            admitted.extend(
                window
                for window, score in zip(windows, scores, strict=True)
                if score["candidate"] == "VI"
            )
        minimum_windows = 1 if len(wave) < 2 * window_size else 2
        if len(admitted) < minimum_windows:
            message = (
                "Bộ lọc chưa nhận ra đủ lời nói tiếng Việt."
                if had_speech
                else "Bản ghi có quá ít lời nói đủ rõ để phân tích."
            )
            raise AnalysisError(422, "gate_rejected", message)
        return admitted

    return admit


def load_audio_classifier():
    import torch
    from safetensors.torch import load_file
    from scipy.special import softmax
    from transformers import AutoFeatureExtractor, Wav2Vec2Config, Wav2Vec2Model

    from models.audio_classification.src.handoff_package import verify_package
    from models.audio_classification.src.label_schema import (
        LEGACY_IDS,
        aggregate_10_to_6,
        schema,
    )
    from models.audio_classification.src.recording_demo import MIN_CONSENSUS
    from models.audio_classification.src.standard_inference import format_probabilities

    root = MODELS / "audio_classification"
    verify_package(root)
    folder = root / "model"
    config = read_json(folder / "experiment_config.json")
    if (
        config["family"],
        config["architecture"],
        config.get("label_space", "legacy_10"),
    ) != ("wav2vec2", "flat", "legacy_10"):
        raise ValueError("Unexpected audio model architecture")
    schema(config)  # Validate the exported class order before interpreting logits.
    temperature = float(read_json(folder / "calibration.json")["class"])
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Invalid audio calibration temperature")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    encoder_config = Wav2Vec2Config.from_dict(config["encoder_config"])
    processor = AutoFeatureExtractor.from_pretrained(
        folder / "processor", local_files_only=True
    )
    width = int(config["projection_size"])

    class AccentClassifier(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = Wav2Vec2Model(encoder_config)
            self.projector = torch.nn.Linear(encoder_config.hidden_size, width)
            self.dropout = torch.nn.Dropout(config["head_dropout"])
            self.class_head = torch.nn.Linear(width, len(LEGACY_IDS))

        def forward(self, inputs, lengths):
            encoder_inputs = {"input_values": inputs["input_values"]}
            if encoder_config.feat_extract_norm == "layer":
                encoder_inputs["attention_mask"] = inputs["attention_mask"]
            hidden = self.encoder(**encoder_inputs, return_dict=True).last_hidden_state
            for kernel, stride in zip(
                encoder_config.conv_kernel, encoder_config.conv_stride, strict=True
            ):
                lengths = torch.div(lengths - kernel, stride, rounding_mode="floor") + 1
            lengths = lengths.clamp(min=1, max=hidden.shape[1])
            mask = (
                torch.arange(hidden.shape[1], device=hidden.device)[None, :]
                < lengths[:, None]
            )
            pooled = (hidden * mask[:, :, None].to(hidden.dtype)).sum(1) / lengths[
                :, None
            ].to(hidden.dtype)
            return self.class_head(self.dropout(self.projector(pooled)))

    model = AccentClassifier()
    model.load_state_dict(load_file(str(folder / "best.safetensors")), strict=True)
    model.to(device).eval()

    def predict(admitted):
        weighted = dict.fromkeys(LEGACY_IDS, 0.0)
        votes = {}
        total_speech = 0
        segment_size = int(config["segment_seconds"]) * SAMPLE_RATE
        with torch.inference_mode():
            for crop, voiced in admitted:
                logits = []
                for start in range(0, len(crop), segment_size):
                    part = crop[start : start + segment_size]
                    if len(part) < SAMPLE_RATE:
                        continue
                    inputs = processor(
                        part,
                        sampling_rate=SAMPLE_RATE,
                        return_tensors="pt",
                        return_attention_mask=True,
                        padding="max_length",
                        truncation=True,
                        max_length=segment_size,
                    )
                    inputs = {key: tensor.to(device) for key, tensor in inputs.items()}
                    logits.append(
                        model(inputs, torch.tensor([len(part)], device=device))
                        .float()
                        .cpu()
                        .numpy()[0]
                    )
                values = softmax(
                    np.mean(np.stack(logits), axis=0, keepdims=True) / temperature,
                    axis=1,
                )[0]
                probabilities = dict(zip(LEGACY_IDS, map(float, values), strict=True))
                six = aggregate_10_to_6(probabilities)
                candidate = max(six, key=six.get)
                votes[candidate] = votes.get(candidate, 0) + voiced
                total_speech += voiced
                for label, probability in probabilities.items():
                    weighted[label] += probability * voiced
        six = aggregate_10_to_6(
            {label: value / total_speech for label, value in weighted.items()}
        )
        top = max(six, key=six.get)
        if votes.get(top, 0) / total_speech < MIN_CONSENSUS:
            raise AnalysisError(
                422,
                "insufficient_agreement",
                "Các đoạn ghi âm chưa cho kết quả phương ngữ nhất quán.",
            )
        return format_probabilities(six)

    return predict
