"""Optional two-clip same-speaker readout over independently encoded four-second clips."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import numpy.typing as npt

from .audio import SAMPLE_RATE
from .weights import TWO_CLIP_CONFIG

TWO_CLIP_TASK = "same_speaker_two_clip"
CLIP_SECONDS = 4.0
CLIP_SAMPLES = round(CLIP_SECONDS * SAMPLE_RATE)
PAIR_FEATURES = ("absolute_difference", "elementwise_product", "cosine_similarity")

Embeddings = npt.NDArray[np.float32]


def pool_clip_frames(frames: npt.ArrayLike) -> Embeddings:
    """Mean of the native frames of one clip, rounded to float16 and accumulated in float32."""
    native = np.asarray(frames)
    if native.ndim != 2 or not len(native):
        raise ValueError("Expected nonempty native frames of shape (frames, size)")
    return np.asarray(
        native.astype(np.float16).astype(np.float32).sum(axis=0, dtype=np.float32) / len(native),
        dtype=np.float32,
    )


@dataclass(frozen=True)
class TwoClipReadout:
    """Standardized logistic readout over the pair features of two clip embeddings."""

    layer: int
    embedding_size: int
    thresholds: Mapping[str, float]
    cosine_floor: float
    scaler_mean: Embeddings
    scaler_scale: Embeddings
    coef: Embeddings
    intercept: float

    @classmethod
    def from_paths(cls, paths: Mapping[str, Path]) -> TwoClipReadout | None:
        """The readout among downloaded model files, or None when they do not include it."""
        if TWO_CLIP_CONFIG not in paths:
            return None
        from safetensors.numpy import load_file

        config = json.loads(paths[TWO_CLIP_CONFIG].read_text())
        weights = str(Path(TWO_CLIP_CONFIG).parent / config["readout"]["file"])
        return cls.from_config(config, load_file(str(paths[weights])))

    @classmethod
    def from_config(cls, config: Mapping[str, Any], weights: Mapping[str, Any]) -> TwoClipReadout:
        size = config.get("embedding_size")
        audio = config.get("audio", {})
        pooling = config.get("pooling", {})
        readout = config.get("readout", {})
        if (
            not isinstance(size, int)
            or size <= 0
            or config.get("pair_feature_size") != 2 * size + 1
            or tuple(config.get("pair_features", ())) != PAIR_FEATURES
            or audio.get("sample_rate_hz") != SAMPLE_RATE
            or audio.get("samples_per_clip") != CLIP_SAMPLES
            or audio.get("channels") != 1
            or audio.get("encode_clips_independently") is not True
            or pooling.get("method") != "mean_over_valid_native_frames"
            or pooling.get("frame_dtype") != "float16"
            or pooling.get("accumulator_dtype") != "float32"
            or readout.get("type") != "standardization_then_logistic_sigmoid"
            or readout.get("dtype") != "float32"
            or config.get("positive_decision") != "score >= threshold"
            or not isinstance(config.get("layer"), int)
            or config["layer"] < 1
        ):
            raise ValueError("Unsupported two-clip readout configuration")
        features = 2 * size + 1
        arrays = {}
        for name in ("scaler_mean", "scaler_scale", "coef"):
            value = np.asarray(weights[name], dtype=np.float32)
            if value.shape != (features,) or not np.isfinite(value).all():
                raise ValueError(f"Two-clip readout tensor {name} must have shape ({features},)")
            arrays[name] = value
        if not (arrays["scaler_scale"] > 0).all():
            raise ValueError("Two-clip readout scales must be positive")
        intercept = np.asarray(weights["intercept"], dtype=np.float32)
        if intercept.size != 1 or not np.isfinite(intercept).all():
            raise ValueError("Two-clip readout intercept must be one finite value")
        thresholds = {str(k): float(v) for k, v in dict(config.get("thresholds", {})).items()}
        return cls(
            config["layer"],
            size,
            MappingProxyType(thresholds),
            float(config.get("cosine_denominator_floor", 1e-12)),
            arrays["scaler_mean"],
            arrays["scaler_scale"],
            arrays["coef"],
            float(intercept.reshape(())),
        )

    def embeddings(self, values: npt.ArrayLike) -> Embeddings:
        array = np.asarray(values, dtype=np.float32)
        if array.ndim == 1:
            array = array[None]
        if array.ndim != 2 or array.shape[1] != self.embedding_size:
            raise ValueError(f"Expected clip embeddings of size {self.embedding_size}")
        if not np.isfinite(array).all():
            raise ValueError("Clip embeddings must be finite")
        return array

    def pair_features(self, first: npt.ArrayLike, second: npt.ArrayLike) -> Embeddings:
        """``[|a - b|, a * b, cos(a, b)]`` for each row pair, in float32."""
        a, b = self.embeddings(first), self.embeddings(second)
        if a.shape != b.shape:
            raise ValueError("Expected the same number of first and second embeddings")
        product = a * b
        norms = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
        cosine = product.sum(axis=1) / np.maximum(np.float32(self.cosine_floor), norms)
        return np.concatenate((np.abs(a - b), product, cosine[:, None].astype(np.float32)), axis=1)

    def score(self, first: npt.ArrayLike, second: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """Same-speaker probability for each row pair of embeddings."""
        features = (self.pair_features(first, second) - self.scaler_mean) / self.scaler_scale
        logits = features @ self.coef + np.float32(self.intercept)
        return np.asarray(np.exp(-np.logaddexp(0.0, -logits.astype(np.float64))))

    def score_indexed(
        self, embeddings: npt.ArrayLike, pairs: npt.ArrayLike
    ) -> npt.NDArray[np.float64]:
        """Score ``(i, j)`` index pairs into one array of embeddings, so each is sent once."""
        array = self.embeddings(embeddings)
        index = np.asarray(pairs)
        if index.size == 0:
            return np.zeros(0, dtype=np.float64)
        if (
            index.ndim != 2
            or index.shape[1] != 2
            or not np.issubdtype(index.dtype, np.integer)
            or index.min() < 0
            or index.max() >= len(array)
        ):
            raise ValueError("Pairs must be (i, j) indices into the embeddings")
        return self.score(array[index[:, 0]], array[index[:, 1]])

    def threshold(self, language: str | None) -> float | None:
        return None if language is None else self.thresholds.get(language)


def clip_audio(clip: npt.ArrayLike) -> npt.NDArray[np.float32]:
    """One four-second 16 kHz mono clip as float32, or ValueError."""
    array = np.asarray(clip)
    if array.dtype == np.int16:
        array = array / np.float32(32768.0)
    array = np.asarray(array, dtype=np.float32)
    if array.shape != (CLIP_SAMPLES,) or not np.isfinite(array).all():
        raise ValueError(f"Each clip is exactly {CLIP_SAMPLES} finite samples (4 s at 16 kHz)")
    return array
