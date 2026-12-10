from io import BytesIO

import av
import librosa
import numpy as np

from .errors import AnalysisError

SAMPLE_RATE = 16_000
MIN_SECONDS = 5
MAX_SECONDS = 120
MAX_AUDIO_BYTES = 50 * 1024 * 1024


def decode_audio(data: bytes) -> np.ndarray:
    # Pick a demuxer by file signature. Never let a client pick the format or a URL.
    if data.startswith(b"\x1a\x45\xdf\xa3"):
        container_type, codecs = "matroska", {"opus", "vorbis"}
    elif data.startswith(b"fLaC"):
        container_type, codecs = "flac", {"flac"}
    elif data.startswith(b"ID3") or (
        len(data) >= 4 and data[0] == 0xFF and data[1] & 0xE6 == 0xE2
    ):
        container_type, codecs = "mp3", {"mp3", "mp3float"}
    elif data.startswith(b"OggS"):
        container_type, codecs = "ogg", {"opus", "vorbis"}
    elif data[4:8] == b"ftyp":
        container_type, codecs = "mov", {"aac", "opus", "alac"}
    elif data.startswith(b"RIFF") and data[8:12] == b"WAVE":
        container_type, codecs = (
            "wav",
            {"pcm_s16le", "pcm_s24le", "pcm_s32le", "pcm_f32le", "pcm_f64le", "pcm_u8"},
        )
    else:
        raise AnalysisError(
            415, "unsupported_audio", "Định dạng bản ghi không được hỗ trợ."
        )

    chunks = []
    sample_count = 0
    try:
        with av.open(
            BytesIO(data), format=container_type, options={"enable_drefs": "0"}
        ) as container:
            # Audio files may include album art as an attached picture.
            has_other_media = any(
                stream.type != "audio"
                and not (
                    stream.type == "video"
                    and stream.disposition & av.stream.Disposition.attached_pic
                )
                for stream in container.streams
            )
            if len(container.streams.audio) != 1 or has_other_media:
                raise AnalysisError(
                    415, "unsupported_audio", "Tệp phải chứa đúng một luồng âm thanh."
                )
            stream = container.streams.audio[0]
            rate = stream.codec_context.sample_rate
            if stream.codec_context.name not in codecs or not 8_000 <= rate <= 96_000:
                raise AnalysisError(
                    415,
                    "unsupported_audio",
                    "Codec hoặc tần số lấy mẫu không được hỗ trợ.",
                )
            if not 1 <= stream.codec_context.channels <= 2:
                raise AnalysisError(
                    415,
                    "unsupported_audio",
                    "Bản ghi phải là âm thanh mono hoặc stereo.",
                )

            planar = av.AudioResampler(format="fltp")
            # Include a small allowance for encoder priming at the duration boundary.
            for frame in container.decode(stream):
                if (
                    frame.sample_rate != rate
                    or frame.layout != stream.codec_context.layout
                ):
                    raise ValueError("Audio parameters changed during decoding")
                sample_count += frame.samples
                if sample_count > rate * (MAX_SECONDS + 0.1):
                    raise AnalysisError(
                        422, "audio_too_long", "Bản ghi tối đa 120 giây."
                    )
                for converted in planar.resample(frame):
                    chunks.append(converted.to_ndarray().mean(axis=0))
        if not chunks:
            raise ValueError("No decoded audio")
        wave = np.concatenate(chunks)
        if rate != SAMPLE_RATE:
            wave = librosa.resample(wave, orig_sr=rate, target_sr=SAMPLE_RATE)
    except (av.error.FFmpegError, OSError, ValueError, OverflowError) as exc:
        raise AnalysisError(422, "decode_failed", "Không đọc được bản ghi âm.") from exc

    if len(wave) < MIN_SECONDS * SAMPLE_RATE:
        raise AnalysisError(422, "audio_too_short", "Bản ghi cần ít nhất 5 giây.")
    if not np.isfinite(wave).all() or np.sqrt(np.mean(wave**2)) < 0.0001:
        raise AnalysisError(
            422, "invalid_audio", "Bản ghi im lặng hoặc âm lượng quá nhỏ."
        )
    return wave
