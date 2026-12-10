"""Inference dispatch for manifest-backed torch model lanes."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from ._diarization import TASKS
from .audio import SAMPLE_RATE, AudioArray, Mask
from .capabilities import Capability
from .decision import Decision
from .language import LANGUAGES, option_probabilities, resolve_options
from .lexical import normalize
from .model import Marimba
from .pii import PIIDetector
from .questions import Question, UnsupportedQuestion, matches_template
from .readout import sigmoid
from .runtime import RuntimeInfo, select_backend, synchronize
from .two_clip import Embeddings, TwoClipReadout
from .weights import load_manifest
from .windows import EncodedWindow, WindowSnapshot, decoder_snapshot

_CANONICAL_VAD_STEM = "Há fala humana neste áudio?"
# Fitted on the validation calibration split for the shipped head.
_VAD_TEMPERATURE = 0.6540604692061299
_VAD_TAIL_TEMPERATURES = {
    2.0: 0.7869027171235091,
    1.0: 1.2544709139576355,
}


def _render_vad_prompt(stem: str) -> str:
    return (
        f"<|im_start|>user\n{stem}\nA. sim\nB. não\n"
        "Responda só com a letra da opção.<|im_end|>\n<|im_start|>assistant\n"
    )


class PretrainedMarimba(Marimba):
    def __init__(
        self,
        runtime: RuntimeInfo,
        engine: Any,
        manifest: dict[str, Any],
        pii_detector: PIIDetector | None = None,
        encoder_only: bool = False,
    ) -> None:
        super().__init__(runtime)
        self._engine = engine
        self._pii_detector = pii_detector
        self.revision: str = manifest["resolved_revision"]
        self._capabilities = {
            task: replace(
                cap, status="unavailable", evaluation="No weights installed for this lane"
            )
            for task, cap in super().capabilities.items()
        }
        for task in ("turn_end", "language", "term", "voice_activity", *TASKS):
            lane = manifest["lanes"].get(task, {})
            if lane.get("status") not in ("validated", "experimental"):
                continue
            if task in TASKS and (
                lane.get("layer") != 12
                or f"diarization/{task}.safetensors" not in lane.get("files", {})
            ):
                continue
            cap = super().capabilities[task]
            self._capabilities[task] = replace(
                cap,
                status=lane["status"],
                evaluation=(
                    (
                        f"{cap.evaluation}; temperature-scaled on validation; "
                        "default threshold 0.225 from validation"
                    )
                    if task == "voice_activity"
                    else lane.get("evaluation", cap.evaluation)
                ),
            )
            if task in ("language", "term"):
                self._capabilities[task] = replace(
                    self._capabilities[task],
                    evaluation=(
                        self._capabilities[task].evaluation
                        + "; validated on eight-second windows only; longer context is unvalidated"
                    ),
                )
        pii_capability = super().capabilities["pii"]
        self._capabilities["pii"] = replace(
            pii_capability,
            status="experimental" if pii_detector is not None else "unavailable",
            evaluation=(
                "Your detector is unevaluated; a private, curated PII pipeline "
                "scored item F1 0.904 on synthetic speech"
                if pii_detector is not None
                else "Requires a pii_detector"
            ),
        )
        if manifest["lanes"].get("term", {}).get("calibration") != "none":
            raise ValueError("Only explicitly uncalibrated lexical manifests are supported")
        self._encoder_only = encoder_only
        if encoder_only:
            for task in ("language", "term", "pii"):
                self._capabilities[task] = replace(
                    super().capabilities[task],
                    status="unavailable",
                    evaluation="Requires the text decoder; loaded with the audio encoder only",
                )

    @property
    def capabilities(self) -> dict[str, Capability]:
        return dict(self._capabilities)

    @property
    def two_clip(self) -> TwoClipReadout | None:
        return getattr(self._engine, "two_clip", None)

    def _embed_clip_batch(self, clips: Sequence[AudioArray]) -> Embeddings:
        readout = self.two_clip
        assert readout is not None
        with self._encoder_lock:
            return np.asarray(self._engine.embed_clips(clips, readout.layer), dtype=np.float32)

    def _validate(self, questions: Sequence[Question]) -> None:
        for question in questions:
            cap = self._capabilities.get(question.task or "")
            if cap is None:
                raise UnsupportedQuestion(f"Unsupported task {question.task!r}")
            if question.kind not in cap.kinds:
                raise UnsupportedQuestion(f"Task {question.task} supports kinds {cap.kinds}")
            if self._encoder_only and self.lane(question) == "decoder":
                raise UnsupportedQuestion(
                    f"Task {question.task} needs the text decoder, and this model was loaded "
                    "with the audio encoder only; load it without encoder_only to ask it"
                )
            if question.task == "term" and (not question.term or not normalize(question.term)):
                raise UnsupportedQuestion("Term questions require a nonempty quoted term")
            if question.task == "language":
                resolve_options(question.options or ())

    def _encode_snapshot(self, snapshot: WindowSnapshot) -> EncodedWindow:
        if not snapshot.mask.any():
            raise ValueError("Expected a nonempty snapshot")
        with self._encoder_lock:
            synchronize(self.runtime)
            started = perf_counter()
            data = self._engine.encode(snapshot.audio)
            synchronize(self.runtime)
            latency = (perf_counter() - started) * 1000
        return EncodedWindow(snapshot, data["features"], latency, data["audio_features"])

    def encode_many(
        self, snapshots: Sequence[WindowSnapshot], questions: Sequence[Question] | None = None
    ) -> list[EncodedWindow]:
        encode_batch = getattr(self._engine, "encode_batch", None)
        if encode_batch is None or len(snapshots) < 2:
            return super().encode_many(snapshots)
        if any(len(s.audio) != 128000 or not s.mask.any() for s in snapshots):
            raise ValueError("Encoder lanes require nonempty eight-second snapshots")
        with self._encoder_lock:
            synchronize(self.runtime)
            started = perf_counter()
            rows = encode_batch(
                [snapshot.audio for snapshot in snapshots],
                None if questions is None else [question.task or "" for question in questions],
            )
            synchronize(self.runtime)
            latency = (perf_counter() - started) * 1000 / len(snapshots)
        return [
            EncodedWindow(snapshot, data["features"], latency, data["audio_features"])
            for snapshot, data in zip(snapshots, rows, strict=True)
        ]

    def decide_snapshot(
        self, snapshot: WindowSnapshot, questions: Sequence[Question]
    ) -> list[Decision]:
        self._validate(questions)
        return super().decide_snapshot(snapshot, questions)

    def decide_encoded(
        self, encoded: EncodedWindow, questions: Sequence[Question]
    ) -> list[Decision]:
        self._validate(questions)
        if any(self.lane(q) == "encoder" for q in questions) and encoded.snapshot.seconds != 8:
            raise ValueError("Encoder lanes require an eight-second snapshot")
        results: dict[Question, Decision] = {}
        for lane in ("encoder", "decoder"):
            group = [q for q in questions if self.lane(q) == lane]
            if not group:
                continue
            if lane == "decoder":
                aligned = (
                    decoder_snapshot(encoded.snapshot)
                    if any(self._capabilities[q.task or ""].status != "unavailable" for q in group)
                    else encoded.snapshot
                )
                decoder_encoded = (
                    encoded if aligned is encoded.snapshot else self._encode_snapshot(aligned)
                )
                with self._decoder_lock:
                    decisions = self._timed_decide(decoder_encoded, group)
            else:
                decisions = self._timed_decide(encoded, group)
            results.update(zip(group, decisions, strict=True))
        return [results[q] for q in questions]

    def _timed_decide(self, encoded: EncodedWindow, questions: list[Question]) -> list[Decision]:
        synchronize(self.runtime)
        started = perf_counter()
        decisions = self._decide(encoded, questions)
        synchronize(self.runtime)
        latency = (perf_counter() - started) * 1000
        return [replace(d, latency_ms=latency) for d in decisions]

    def decide_window(
        self,
        window: AudioArray,
        mask: Mask,
        questions: list[Question],
        start_s: float,
        end_s: float,
    ) -> list[Decision]:
        self._validate(questions)
        if not questions:
            return []
        if window.shape != (128000,) or mask.shape != window.shape or not mask.any():
            raise ValueError(
                "Expected a nonempty right-aligned eight-second window with a valid mask"
            )
        snapshot = WindowSnapshot(window, mask, start_s, end_s)
        if all(self.lane(q) == "decoder" for q in questions):
            snapshot = decoder_snapshot(snapshot)
        active = any(self._capabilities[q.task or ""].status != "unavailable" for q in questions)
        encoded = self.encode(snapshot) if active else EncodedWindow(snapshot)
        return self.decide_encoded(encoded, questions)

    def _decide(
        self,
        encoded: EncodedWindow,
        questions: list[Question],
    ) -> list[Decision]:
        active = {
            q.task for q in questions if self._capabilities[q.task or ""].status != "unavailable"
        }
        snapshot = encoded.snapshot
        mask = snapshot.mask
        diarization_tasks = active.intersection(TASKS) if mask.all() else set()
        diarization = (
            self._engine.diarization(encoded.features, diarization_tasks)
            if diarization_tasks
            else {}
        )
        start_s, end_s = snapshot.window_start_s, snapshot.window_end_s
        features, audio = encoded.features, encoded.audio_features
        turn = self._engine.turn_end(features, mask) if "turn_end" in active else None
        resolved = {q: resolve_options(q.options or ()) for q in questions if q.task == "language"}
        options = sorted(
            {code for mapping in resolved.values() for code in mapping.values() if code is not None}
        )
        if any(None in mapping.values() for mapping in resolved.values()):
            options = sorted(LANGUAGES)
        prefill = getattr(self._engine, "prefill", None)
        prefix = (
            prefill(audio)
            if prefill is not None and "language" in active and {"term", "pii"} & active
            else None
        )
        language = (
            self._engine.language_scores(audio, options, prefix=prefix)
            if "language" in active
            else {}
        )
        hypotheses = self._engine.hypotheses(audio, prefix=prefix) if "term" in active else []
        pii_transcript = (
            hypotheses[0]
            if "term" in active
            else self._engine.transcript(audio, prefix=prefix)
            if "pii" in active
            else None
        )
        decisions = []
        for question in questions:
            task = question.task or ""
            cap = self._capabilities[task]
            value: bool | float | str | None = None
            probability = score = None
            probabilities = None
            if cap.status != "unavailable":
                if task == "turn_end" and turn is not None:
                    score, probability = map(float, turn)
                    value = (
                        probability
                        if question.kind == "score"
                        else probability >= question.resolved_threshold
                    )
                elif task == "language":
                    probabilities = option_probabilities(language, resolved[question])
                    value = max(probabilities, key=probabilities.__getitem__)
                    probability = probabilities[value]
                elif task == "term":
                    probability = score = float(self._engine.term_score(question.term, hypotheses))
                    value = probability >= question.resolved_threshold
                elif (
                    task == "pii" and pii_transcript is not None and self._pii_detector is not None
                ):
                    value = bool(self._pii_detector(pii_transcript))
                elif task == "voice_activity":
                    stem = (
                        _CANONICAL_VAD_STEM
                        if matches_template("voice_activity", question.text)
                        else question.text
                    )
                    head_mask = mask
                    temperature = _VAD_TEMPERATURE
                    if question.seconds is not None:
                        head_mask = mask.copy()
                        tail_samples = int(question.seconds * SAMPLE_RATE)
                        head_mask[:-tail_samples] = False
                        temperature = _VAD_TAIL_TEMPERATURES[question.seconds]
                    score = float(
                        self._engine.head_score(features, head_mask, _render_vad_prompt(stem))
                    )
                    probability = sigmoid(score / temperature)
                    value = (
                        probability
                        if question.kind == "score"
                        else probability >= question.resolved_threshold
                    )
                elif task in diarization:
                    distribution = diarization[task]
                    if task == "speaker_count":
                        probabilities = {
                            option: float(distribution[("0", "1", "2", "3+").index(option)])
                            for option in question.options or ()
                        }
                        value = max(probabilities, key=probabilities.__getitem__)
                        probability = probabilities[value]
                    else:
                        probability = score = float(distribution[1])
                        value = (
                            probability
                            if question.kind == "score"
                            else probability >= question.resolved_threshold
                        )
            decisions.append(
                Decision(
                    question,
                    task,
                    question.kind,
                    value,
                    probability,
                    probabilities,
                    score,
                    question.resolved_threshold,
                    max(start_s, end_s - question.seconds)
                    if question.seconds is not None
                    else start_s,
                    end_s,
                    status=cap.status,
                )
            )
        return self._apply_calibrations(decisions)


def load_pretrained(
    repo: str,
    revision: str | None,
    device: str,
    backend: str,
    dtype: str,
    pii_detector: PIIDetector | None = None,
    encoder_only: bool = False,
    encoder_dir: str | Path | None = None,
) -> Marimba:
    encoder_only = encoder_only or encoder_dir is not None
    if backend not in ("auto", "torch"):
        raise ValueError("These model lanes require backend='torch'; ONNX is not available yet")
    runtime = select_backend("torch", device, dtype)
    manifest, paths = load_manifest(repo, revision)
    try:
        from ._qwen import QwenEngine
    except ImportError as error:
        raise ImportError("Install marimba-audio[torch] to load Qwen3-ASR model lanes") from error
    engine = QwenEngine(runtime, paths, encoder_only, encoder_dir)
    return PretrainedMarimba(runtime, engine, manifest, pii_detector, encoder_only)
