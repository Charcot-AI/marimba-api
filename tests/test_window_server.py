import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from marimba import Question
from marimba.server import ServerConfig, create_app
from marimba.testing import FakeMarimba
from marimba.window_server import (
    CLIP_BYTES,
    MAX_CLIP_EMBEDDINGS,
    MAX_CLIPS,
    MAX_PAIR_WINDOWS,
    WINDOW_BYTES,
    decode_embeddings,
    encode_embeddings,
)

ROOT = Path(__file__).parents[1]
OCTETS = {"Content-Type": "application/octet-stream"}
WINDOW_QUESTIONS = [
    {"task": "voice_activity", "seconds": 1, "threshold": 0.1},
    {"task": "turn_end"},
    {"task": "speaker_change", "kind": "score"},
    {"task": "speaker_count"},
]


def pcm(frequency: float = 220.0, windows: int = 1) -> bytes:
    t = np.arange(128000 * windows) / 16000
    return (0.2 * np.sin(2 * np.pi * frequency * t) * 32767).astype("<i2").tobytes()


def post(
    client: TestClient, path: str, questions: Any, body: bytes, **headers: str
) -> tuple[int, dict[str, Any]]:
    sent = {**OCTETS, "Marimba-Questions": json.dumps(questions), **headers}
    response = client.post(path, content=body, headers=sent)
    return response.status_code, response.json()


@pytest.fixture
def client() -> TestClient:
    return TestClient(create_app(FakeMarimba()))


def test_window_request_answers_each_question_in_order(client: TestClient) -> None:
    status, payload = post(client, "/v1/windows", WINDOW_QUESTIONS, pcm())
    assert status == 200
    assert payload["object"] == "window.decisions"
    assert payload["model"] == "charcot-ai/marimba"
    assert payload["latency_ms"] >= 0
    decisions = payload["decisions"]
    assert [d["task"] for d in decisions] == [q["task"] for q in WINDOW_QUESTIONS]
    assert [d["kind"] for d in decisions] == ["noul", "score", "score", "choice"]
    assert decisions[0]["threshold"] == 0.1
    assert (decisions[0]["window_start_s"], decisions[0]["window_end_s"]) == (7.0, 8.0)
    assert isinstance(decisions[0]["value"], bool)
    assert decisions[1]["value"] == decisions[1]["probability"]
    assert set(decisions[3]["probabilities"]) == {"0", "1", "2", "3+"}
    assert set(decisions[0]) == {
        "task",
        "kind",
        "value",
        "probability",
        "probabilities",
        "threshold",
        "status",
        "calibrated",
        "window_start_s",
        "window_end_s",
    }


def test_window_request_matches_the_python_api(client: TestClient) -> None:
    body = pcm()
    window = np.frombuffer(body, dtype="<i2").astype(np.float32) / 32768.0
    expected = FakeMarimba().decide_windows(
        [window], [Question.score("Has the speaker finished?")]
    )[0][0]
    _, payload = post(client, "/v1/windows", [{"task": "turn_end"}], body)
    assert payload["decisions"][0]["probability"] == expected.probability


@pytest.mark.parametrize("batched", [False, True])
def test_pair_request_answers_each_window_in_order(batched: bool) -> None:
    client = TestClient(create_app(FakeMarimba(), ServerConfig(batched_encoder=batched)))
    two_voices = pcm(110.0)[: WINDOW_BYTES // 2] + pcm(330.0)[WINDOW_BYTES // 2 :]
    body = pcm(220.0) + two_voices + pcm(220.0)
    question = [{"task": "same_speaker", "kind": "score"}]
    status, payload = post(client, "/v1/pairs", question, body)
    assert status == 200
    assert payload["object"] == "pair.decisions"
    values = [d["value"] for d in payload["decisions"]]
    assert len(values) == 3
    # The middle window holds one voice per half; the fake reads pitch per half.
    assert values[0] == values[2] > 0.99 and values[1] < 0.2


@pytest.mark.parametrize(
    ("path", "questions", "body", "status", "code"),
    [
        ("/v1/windows", WINDOW_QUESTIONS, pcm()[:-2], 400, "invalid_audio_length"),
        ("/v1/windows", WINDOW_QUESTIONS, b"", 400, "invalid_audio_length"),
        ("/v1/windows", WINDOW_QUESTIONS, pcm(windows=2), 413, "request_too_large"),
        ("/v1/windows", [], pcm(), 400, "invalid_questions"),
        ("/v1/windows", {"task": "turn_end"}, pcm(), 400, "invalid_questions"),
        ("/v1/windows", [{"task": "turn_end"}] * 9, pcm(), 400, "invalid_questions"),
        ("/v1/windows", [{"task": "language"}], pcm(), 400, "invalid_questions"),
        ("/v1/windows", [{"task": "turn_end", "text": "x"}], pcm(), 400, "invalid_questions"),
        ("/v1/windows", [{"task": "turn_end", "kind": "choice"}], pcm(), 400, "invalid_questions"),
        ("/v1/windows", [{"task": "turn_end", "threshold": 2}], pcm(), 400, "invalid_questions"),
        ("/v1/windows", [{"task": "turn_end", "seconds": 1}], pcm(), 400, "invalid_questions"),
        (
            "/v1/windows",
            [{"task": "voice_activity", "seconds": 3}],
            pcm(),
            400,
            "invalid_questions",
        ),
        (
            "/v1/windows",
            [{"task": "speaker_count", "threshold": 0.5}],
            pcm(),
            400,
            "invalid_questions",
        ),
        ("/v1/pairs", [{"task": "turn_end"}], pcm(), 400, "invalid_questions"),
        ("/v1/pairs", [{"task": "same_speaker"}] * 2, pcm(), 400, "invalid_questions"),
        ("/v1/pairs", [{"task": "same_speaker"}], pcm() + b"\0\0", 400, "invalid_audio_length"),
        (
            "/v1/pairs",
            [{"task": "same_speaker"}],
            bytes(WINDOW_BYTES * (MAX_PAIR_WINDOWS + 1)),
            413,
            "request_too_large",
        ),
    ],
)
def test_request_errors(
    client: TestClient, path: str, questions: Any, body: bytes, status: int, code: str
) -> None:
    got, payload = post(client, path, questions, body)
    assert (got, payload["error"]["code"]) == (status, code)
    assert payload["error"]["type"] == "invalid_request_error"


def test_header_and_media_type_errors(client: TestClient) -> None:
    missing = client.post("/v1/windows", content=pcm(), headers=OCTETS)
    assert (missing.status_code, missing.json()["error"]["code"]) == (400, "invalid_questions")
    malformed = client.post(
        "/v1/windows", content=pcm(), headers={**OCTETS, "Marimba-Questions": "[{"}
    )
    assert malformed.json()["error"]["code"] == "invalid_questions"
    status, payload = post(
        client, "/v1/windows", WINDOW_QUESTIONS, pcm(), **{"Content-Type": "application/json"}
    )
    assert (status, payload["error"]["code"]) == (415, "unsupported_media_type")


def test_bearer_token_and_capacity() -> None:
    secured = TestClient(create_app(FakeMarimba(), ServerConfig(api_key="synthetic-token")))
    status, payload = post(secured, "/v1/windows", WINDOW_QUESTIONS, pcm())
    assert (status, payload["error"]["code"]) == (401, "invalid_api_key")
    status, _ = post(
        secured, "/v1/pairs", [{"task": "speaker_change"}], pcm(), Authorization="Bearer nope"
    )
    assert status == 401
    status, _ = post(
        secured,
        "/v1/windows",
        WINDOW_QUESTIONS,
        pcm(),
        Authorization="Bearer synthetic-token",
    )
    assert status == 200
    assert secured.get("/health").status_code == 200


def test_inference_failure_returns_no_detail(caplog: pytest.LogCaptureFixture) -> None:
    class Broken(FakeMarimba):
        def decide_windows(self, *args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("synthetic secret detail")

    client = TestClient(create_app(Broken()))
    status, payload = post(client, "/v1/windows", WINDOW_QUESTIONS, pcm())
    assert (status, payload["error"]["code"]) == (500, "server_error")
    assert "synthetic secret detail" not in caplog.text + json.dumps(payload)
    # The slot is released after a failure.
    assert post(client, "/v1/windows", WINDOW_QUESTIONS, pcm())[0] == 500


def test_unavailable_task_is_rejected() -> None:
    class NoDiarization(FakeMarimba):
        @property
        def capabilities(self) -> Any:
            from dataclasses import replace

            caps = super().capabilities
            return {**caps, "same_speaker": replace(caps["same_speaker"], status="unavailable")}

    client = TestClient(create_app(NoDiarization()))
    status, payload = post(client, "/v1/pairs", [{"task": "same_speaker"}], pcm())
    assert (status, payload["error"]["code"]) == (400, "invalid_questions")


def test_contract_examples_match_the_server(client: TestClient) -> None:
    doc = (ROOT / "docs" / "window-server.md").read_text()
    for header in re.findall(r"-H 'Marimba-Questions: (\[.*?\])'", doc):
        questions = json.loads(header)
        path = "/v1/pairs" if len(questions) == 1 else "/v1/windows"
        assert post(client, path, questions, pcm())[0] == 200
    for constant in (str(WINDOW_BYTES), f"`1 <= N <= {MAX_PAIR_WINDOWS}`", "4096 bytes"):
        assert constant in doc.replace(",", "")


def test_fake_server_follows_the_documented_fixture(client: TestClient) -> None:
    doc = (ROOT / "docs" / "window-server.md").read_text()
    scope: dict[str, Any] = {}
    section = doc[doc.index("### Fixture recipe") :]
    exec(re.search(r"```python\n(.*?)```", section, re.S).group(1), scope)
    stream = scope["pcm"]
    # The window ending 7 s into the fixture has the voice change on its 6 s / 2 s split.
    window = bytes(WINDOW_BYTES - 7 * 32000) + stream[: 7 * 32000]
    status, payload = post(client, "/v1/windows", WINDOW_QUESTIONS, window)
    assert status == 200
    speech, turn_end, change, count = payload["decisions"]
    assert speech["value"] is True and speech["probability"] == pytest.approx(1.0, abs=0.01)
    assert turn_end["probability"] == pytest.approx(0.0, abs=0.01)
    assert change["probability"] == pytest.approx(0.87, abs=0.01)
    assert count["value"] == "2"
    silent = post(client, "/v1/windows", WINDOW_QUESTIONS, bytes(WINDOW_BYTES))[1]["decisions"]
    assert silent[0]["value"] is False and silent[3]["value"] == "0"
    # The window ending 14.5 s in holds the utterance that trails off.
    ended = stream[int(6.5 * 32000) : int(14.5 * 32000)]
    assert post(client, "/v1/windows", [{"task": "turn_end"}], ended)[1]["decisions"][0][
        "value"
    ] == pytest.approx(0.80, abs=0.01)
    a, b = stream[32000 : 5 * 32000], stream[5 * 32000 : 9 * 32000]
    question = [{"task": "same_speaker", "kind": "noul"}]
    answers = post(client, "/v1/pairs", question, a + a + a + b)[1]["decisions"]
    assert [d["value"] for d in answers] == [True, False]


def clip_pcm(frequency: float) -> bytes:
    return pcm(frequency)[:CLIP_BYTES]


def test_clip_embeddings_are_sent_once_and_scored_in_many_pairs(client: TestClient) -> None:
    response = client.post(
        "/v1/clips", content=clip_pcm(220.0) + clip_pcm(110.0) + clip_pcm(220.0), headers=OCTETS
    )
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/octet-stream"
    size = int(response.headers["Marimba-Embedding-Size"])
    assert float(response.headers["Marimba-Latency-Ms"]) >= 0
    embeddings = decode_embeddings(response.content, size)
    assert embeddings.shape == (3, size)
    model = FakeMarimba()
    clips = [np.frombuffer(clip_pcm(f), dtype="<i2") / 32768.0 for f in (220.0, 110.0, 220.0)]
    np.testing.assert_array_equal(embeddings, model.embed_clips(clips))
    pairs = [[0, 1], [0, 2], [1, 2]]
    scored = client.post(
        "/v1/clip-pairs",
        content=encode_embeddings(embeddings),
        headers={**OCTETS, "Marimba-Pairs": json.dumps(pairs), "Marimba-Language": "pt"},
    )
    assert scored.status_code == 200
    payload = scored.json()
    assert payload["object"] == "clip_pair.scores"
    assert payload["scores"] == pytest.approx(list(model.score_clip_pairs(embeddings, pairs)))
    assert payload["threshold"] == 0.5 and payload["language"] == "pt"
    assert payload["same_speaker"] == [False, True, False]
    unknown = client.post(
        "/v1/clip-pairs",
        content=encode_embeddings(embeddings),
        headers={**OCTETS, "Marimba-Pairs": "[[0,1]]", "Marimba-Language": "xx"},
    ).json()
    assert unknown["threshold"] is None and unknown["same_speaker"] is None


@pytest.mark.parametrize(
    ("path", "body", "headers", "status", "code"),
    [
        ("/v1/clips", b"", {}, 400, "invalid_audio_length"),
        ("/v1/clips", bytes(CLIP_BYTES + 2), {}, 400, "invalid_audio_length"),
        ("/v1/clips", bytes(CLIP_BYTES * (MAX_CLIPS + 1)), {}, 413, "request_too_large"),
        ("/v1/clip-pairs", bytes(4), {"Marimba-Pairs": "[[0,0]]"}, 400, "invalid_embeddings"),
        ("/v1/clip-pairs", bytes(8), {}, 400, "invalid_pairs"),
        ("/v1/clip-pairs", bytes(8), {"Marimba-Pairs": "[[0,1]]"}, 400, "invalid_pairs"),
        ("/v1/clip-pairs", bytes(8), {"Marimba-Pairs": "[[0,true]]"}, 400, "invalid_pairs"),
        ("/v1/clip-pairs", bytes(8), {"Marimba-Pairs": "[]"}, 400, "invalid_pairs"),
        (
            "/v1/clip-pairs",
            np.array([np.nan, 0], dtype="<f4").tobytes(),
            {"Marimba-Pairs": "[[0,0]]"},
            400,
            "invalid_embeddings",
        ),
        (
            "/v1/clip-pairs",
            bytes(8 * (MAX_CLIP_EMBEDDINGS + 1)),
            {"Marimba-Pairs": "[[0,0]]"},
            413,
            "request_too_large",
        ),
    ],
)
def test_clip_request_errors(
    client: TestClient, path: str, body: bytes, headers: dict[str, str], status: int, code: str
) -> None:
    response = client.post(path, content=body, headers={**OCTETS, **headers})
    assert (response.status_code, response.json()["error"]["code"]) == (status, code)


def test_clip_routes_need_the_readout_the_token_and_octets() -> None:
    class NoReadout(FakeMarimba):
        @property
        def two_clip(self) -> Any:
            return None

    for path in ("/v1/clips", "/v1/clip-pairs"):
        response = TestClient(create_app(NoReadout())).post(path, content=b"", headers=OCTETS)
        assert response.json()["error"]["code"] == "two_clip_unavailable"
    secured = TestClient(create_app(FakeMarimba(), ServerConfig(api_key="synthetic-token")))
    response = secured.post("/v1/clips", content=clip_pcm(220.0), headers=OCTETS)
    assert response.status_code == 401
    response = TestClient(create_app(FakeMarimba())).post(
        "/v1/clips", content=clip_pcm(220.0), headers={"Content-Type": "audio/wav"}
    )
    assert response.status_code == 415
