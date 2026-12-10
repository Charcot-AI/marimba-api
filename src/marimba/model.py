"""Shared model interface, independent of any inference engine."""

from __future__ import annotations

import json
import warnings
from collections.abc import Callable, Sequence
from contextvars import ContextVar
from dataclasses import replace
from pathlib import Path
from threading import RLock
from time import perf_counter
from typing import Any, Literal

import numpy as np

from .audio import SAMPLE_RATE, AudioArray, Mask, decode_audio, right_aligned_window
from .calibration import Calibration, fit_platt
from .capabilities import DEFAULT_CAPABILITIES, Capability
from .decision import Decision
from .pii import PIIDetector
from .questions import Question, UnsupportedQuestion
from .runtime import RuntimeInfo, select_backend, synchronize
from .stream import Stream
from .two_clip import Embeddings, TwoClipReadout, clip_audio
from .windows import (
    MAX_DECODER_SECONDS,
    PAIR_LAYOUTS,
    EncodedWindow,
    WindowSnapshot,
    assemble_pair,
    decoder_snapshot,
    full_window,
)


class Marimba:
    def __init__(self, runtime: RuntimeInfo | None = None) -> None:
        self.runtime = runtime if runtime is not None else select_backend()
        self._encoder_lock = RLock()
        self._decoder_lock = RLock()
        self._calibrations: dict[tuple[str, str], Calibration] = {}
        self._calibration_lock = RLock()
        self._fitting: ContextVar[bool] = ContextVar("fitting_calibration", default=False)

    def lane(self, question: Question) -> Literal["encoder", "decoder"]:
        if question.task not in self.capabilities:
            raise UnsupportedQuestion(f"Unsupported task {question.task!r}")
        return "decoder" if question.task in ("language", "term", "pii") else "encoder"

    def _encode_snapshot(self, snapshot: WindowSnapshot) -> EncodedWindow:
        raise NotImplementedError("Implement snapshot encoding in a model backend")

    def encode(self, snapshot: WindowSnapshot) -> EncodedWindow:
        if len(snapshot.audio) != 128000:
            raise ValueError("Encoder lanes require exactly an eight-second snapshot")
        return self._encode_snapshot(snapshot)

    def encode_many(
        self, snapshots: Sequence[WindowSnapshot], questions: Sequence[Question] | None = None
    ) -> list[EncodedWindow]:
        """Encode several eight-second snapshots; backends may share one forward pass.

        With ``questions``, a backend may compute only what those questions read: the result
        then answers them and nothing else.
        """
        return [self.encode(snapshot) for snapshot in snapshots]

    def decide_encoded(
        self, encoded: EncodedWindow, questions: Sequence[Question]
    ) -> list[Decision]:
        raise NotImplementedError("Implement encoded decisions in a model backend")

    def _validate(self, questions: Sequence[Question]) -> None:
        for question in questions:
            self.lane(question)

    def _decide_snapshots(
        self,
        snapshots: Sequence[WindowSnapshot],
        questions: Sequence[Question],
        batched: bool,
        batch_size: int,
    ) -> list[list[Decision]]:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        frozen = list(questions)
        self._validate(frozen)
        if any(self.lane(question) != "encoder" for question in frozen):
            raise ValueError("Window decisions accept encoder questions only")
        if not frozen:
            return [[] for _ in snapshots]
        step = batch_size if batched else 1
        rows = []
        for start in range(0, len(snapshots), step):
            group = snapshots[start : start + step]
            for encoded in self.encode_many(group, frozen) if batched else [self.encode(group[0])]:
                rows.append(
                    [
                        replace(d, latency_ms=d.latency_ms + encoded.encoder_latency_ms)
                        for d in self.decide_encoded(encoded, frozen)
                    ]
                )
        return rows

    def decide_windows(
        self,
        windows: Sequence[Any],
        questions: Sequence[Question],
        *,
        batched: bool = False,
        batch_size: int = 16,
    ) -> list[list[Decision]]:
        """Answer encoder questions on caller-assembled eight-second 16 kHz windows.

        Every sample counts as valid audio and timestamps are relative to the window.
        ``batched=True`` shares one encoder forward per ``batch_size`` windows.
        """
        snapshots = [full_window(window) for window in windows]
        return self._decide_snapshots(snapshots, questions, batched, batch_size)

    def decide_pairs(
        self,
        question: Question,
        pairs: Sequence[tuple[Any, Any]],
        *,
        batched: bool = False,
        batch_size: int = 16,
    ) -> list[Decision]:
        """Answer one pair question for each ``(reference, segment)`` of 16 kHz audio."""
        task = question.task or ""
        if task not in PAIR_LAYOUTS:
            raise ValueError(f"Pair questions are {', '.join(PAIR_LAYOUTS)}")
        windows = [assemble_pair(task, reference, segment) for reference, segment in pairs]
        rows = self.decide_windows(windows, [question], batched=batched, batch_size=batch_size)
        return [row[0] for row in rows]

    @property
    def two_clip(self) -> TwoClipReadout | None:
        """The optional two-clip same-speaker readout, when the loaded weights include it."""
        return None

    def _embed_clip_batch(self, clips: Sequence[AudioArray]) -> Embeddings:
        raise UnsupportedQuestion("This model has no two-clip same-speaker readout")

    def embed_clips(self, clips: Sequence[Any], *, batch_size: int = 32) -> Embeddings:
        """One two-clip embedding per four-second 16 kHz clip, each clip encoded on its own.

        Embeddings can be kept and scored with :meth:`score_clip_pairs` against any later
        clip, so a reference clip is encoded once.
        """
        readout = self.two_clip
        if readout is None:
            raise UnsupportedQuestion("This model has no two-clip same-speaker readout")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        arrays = [clip_audio(clip) for clip in clips]
        rows = [
            readout.embeddings(self._embed_clip_batch(arrays[start : start + batch_size]))
            for start in range(0, len(arrays), batch_size)
        ]
        if not rows:
            return np.zeros((0, readout.embedding_size), dtype=np.float32)
        return np.concatenate(rows)

    def score_clip_pairs(self, embeddings: Any, pairs: Sequence[tuple[int, int]]) -> Any:
        """Same-speaker probability of each ``(i, j)`` pair of rows of ``embeddings``."""
        readout = self.two_clip
        if readout is None:
            raise UnsupportedQuestion("This model has no two-clip same-speaker readout")
        return readout.score_indexed(embeddings, np.asarray(pairs, dtype=np.int64).reshape(-1, 2))

    def decide_snapshot(
        self, snapshot: WindowSnapshot, questions: Sequence[Question]
    ) -> list[Decision]:
        if any(self.lane(question) != "decoder" for question in questions):
            raise ValueError("decide_snapshot accepts decoder questions only")
        if not 0 < snapshot.seconds <= MAX_DECODER_SECONDS or not snapshot.mask.any():
            raise ValueError(
                f"Decoder snapshots must contain audio and be <= {MAX_DECODER_SECONDS} seconds"
            )
        if not questions:
            return []
        return self.decide_encoded(self._encode_snapshot(decoder_snapshot(snapshot)), questions)

    def calibrate(
        self,
        audio: Sequence[Any],
        labels: Sequence[bool | int],
        question: Question,
        *,
        method: str = "platt",
        batch_size: int = 16,
    ) -> Calibration:
        if question.task == "pii":
            raise ValueError("PII decisions do not expose probabilities and cannot be calibrated")
        if question.kind == "choice" or method != "platt":
            raise ValueError("Platt calibration supports noul/score questions only")
        if batch_size <= 0 or len(audio) != len(labels) or len(labels) == 0:
            raise ValueError("Audio and labels must have equal nonzero lengths; batch_size > 0")
        if any(label not in (0, 1) for label in labels) or not 0 < sum(labels) < len(labels):
            raise ValueError("Calibration requires both positive and negative 0/1 labels")
        if len(labels) < 100:
            warnings.warn(
                "Calibration has fewer than 100 labeled windows", UserWarning, stacklevel=2
            )
        token = self._fitting.set(True)
        try:
            rows = self.batch(audio, [question], batch_size=batch_size)
        finally:
            self._fitting.reset(token)
        probabilities = [row[0].probability for row in rows]
        if any(probability is None for probability in probabilities):
            raise ValueError("Cannot calibrate a lane without probabilities")
        a, b = fit_platt(probabilities, labels)
        calibration = Calibration(
            question.text,
            question.kind,
            method,
            a,
            b,
            len(labels),
            int(sum(labels)),
            getattr(self, "revision", None),
        )
        with self._calibration_lock:
            self._calibrations[(question.text, question.kind)] = calibration
        return calibration

    def _apply_calibrations(self, decisions: list[Decision]) -> list[Decision]:
        if self._fitting.get():
            return decisions
        with self._calibration_lock:
            calibrations = dict(self._calibrations)
        results = []
        for decision in decisions:
            calibration = calibrations.get((decision.question.text, decision.kind))
            if calibration is not None and decision.probability is not None:
                probability = calibration.apply(decision.probability)
                value = (
                    probability >= decision.threshold if decision.kind == "noul" else probability
                )
                decision = replace(decision, probability=probability, value=value, calibrated=True)
            results.append(decision)
        return results

    def save_calibrations(self, path: str | Path) -> None:
        with self._calibration_lock:
            records = [calibration.to_dict() for calibration in self._calibrations.values()]
        Path(path).write_text(json.dumps({"format_version": 1, "calibrations": records}, indent=2))

    def load_calibrations(self, path: str | Path) -> None:
        data = json.loads(Path(path).read_text())
        if not isinstance(data, dict) or data.get("format_version") != 1:
            raise ValueError("Unsupported calibration file")
        if not isinstance(data.get("calibrations"), list):
            raise ValueError("Invalid calibration records")
        records = [Calibration.from_dict(record) for record in data["calibrations"]]
        with self._calibration_lock:
            self._calibrations.update(
                {(record.question, record.kind): record for record in records}
            )

    def clear_calibration(self, question: Question) -> None:
        with self._calibration_lock:
            self._calibrations.pop((question.text, question.kind), None)

    @classmethod
    def from_pretrained(
        cls,
        repo: str = "charcot-ai/marimba",
        revision: str | None = None,
        device: str = "auto",
        backend: str = "auto",
        dtype: str = "auto",
        pii_detector: PIIDetector | None = None,
        encoder_only: bool = False,
        encoder_dir: str | Path | None = None,
    ) -> Marimba:
        """Load the pinned model.

        ``encoder_only`` loads the audio tower without the text decoder: the encoder lanes
        answer as before and ``language``, ``term`` and ``pii`` become unavailable.
        ``encoder_dir`` reads that tower from a directory written by
        ``marimba export-encoder`` instead of the full encoder checkpoint, and implies
        ``encoder_only``.
        """
        from .pretrained import load_pretrained

        return load_pretrained(
            repo, revision, device, backend, dtype, pii_detector, encoder_only, encoder_dir
        )

    @property
    def capabilities(self) -> dict[str, Capability]:
        return dict(DEFAULT_CAPABILITIES)

    def decide_window(
        self,
        window: AudioArray,
        mask: Mask,
        questions: list[Question],
        start_s: float,
        end_s: float,
    ) -> list[Decision]:
        raise NotImplementedError("Implement shared-window inference in a model backend")

    def __call__(
        self, audio: Any, questions: Sequence[Question], sampling_rate: int | None = None
    ) -> list[Decision]:
        samples = decode_audio(audio, sampling_rate)
        window, mask = right_aligned_window(samples)
        end = len(samples) / SAMPLE_RATE
        synchronize(self.runtime)
        started = perf_counter()
        decisions = self.decide_window(window, mask, list(questions), max(0.0, end - 8), end)
        synchronize(self.runtime)
        latency = (perf_counter() - started) * 1000
        return [replace(d, latency_ms=latency) for d in decisions]

    def batch(
        self,
        audios: Sequence[Any],
        questions: Sequence[Question],
        batch_size: int = 16,
        *,
        batched: bool = False,
    ) -> list[list[Decision]]:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        # Decoder questions keep the sequential path: only the encoder forward is batched.
        if not batched or any(self.lane(question) != "encoder" for question in questions):
            return [self(audio, questions) for audio in audios]
        rows: list[list[Decision]] = []
        # One group of windows in memory at a time, however many clips there are.
        clips = list(audios)
        for first in range(0, len(clips), batch_size):
            snapshots = []
            for audio in clips[first : first + batch_size]:
                samples = decode_audio(audio)
                window, mask = right_aligned_window(samples)
                end = len(samples) / SAMPLE_RATE
                snapshots.append(WindowSnapshot(window, mask, max(0.0, end - 8), end))
            rows.extend(self._decide_snapshots(snapshots, questions, True, batch_size))
        return rows

    def map_fn(
        self, questions: Sequence[Question], audio_column: str = "audio", prefix: str = "marimba_"
    ) -> Callable[[dict[str, Any]], dict[str, Any]]:
        frozen_questions = list(questions)

        def apply(batch: dict[str, Any]) -> dict[str, Any]:
            results = self.batch(batch[audio_column], frozen_questions)
            return {
                f"{prefix}{index}": [row[index].to_dict() for row in results]
                for index in range(len(frozen_questions))
            }

        return apply

    def stream(
        self,
        questions: Sequence[Question],
        window_seconds: float = 8.0,
        hop_seconds: float = 0.25,
        sample_rate: int = 16000,
        coalesce: bool = False,
        context_seconds: float = 8.0,
        decoder_hop_seconds: float | None = None,
        decoder_context_seconds: float | None = None,
    ) -> Stream:
        return Stream(
            self,
            list(questions),
            window_seconds,
            hop_seconds,
            sample_rate,
            coalesce,
            context_seconds,
            decoder_hop_seconds,
            decoder_context_seconds,
        )
