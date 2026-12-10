import json

import numpy as np
import pytest
from huggingface_hub.errors import EntryNotFoundError

from marimba import UnsupportedQuestion
from marimba.model import Marimba
from marimba.runtime import RuntimeInfo
from marimba.testing import FakeMarimba, fake_two_clip_readout
from marimba.two_clip import CLIP_SAMPLES, TwoClipReadout, clip_audio, pool_clip_frames
from marimba.weights import TWO_CLIP_CONFIG, _two_clip_files

SIZE = 4


def config(**changes):
    base = {
        "layer": 6,
        "audio": {
            "duration_seconds": 4,
            "sample_rate_hz": 16000,
            "channels": 1,
            "samples_per_clip": CLIP_SAMPLES,
            "encode_clips_independently": True,
        },
        "pooling": {
            "method": "mean_over_valid_native_frames",
            "frame_dtype": "float16",
            "accumulator_dtype": "float32",
        },
        "pair_features": ["absolute_difference", "elementwise_product", "cosine_similarity"],
        "embedding_size": SIZE,
        "pair_feature_size": 2 * SIZE + 1,
        "cosine_denominator_floor": 1e-12,
        "readout": {
            "file": "readout.safetensors",
            "dtype": "float32",
            "type": "standardization_then_logistic_sigmoid",
        },
        "thresholds": {"en": 0.6, "pt": 0.3},
        "positive_decision": "score >= threshold",
    }
    return {**base, **changes}


def weights(seed=0):
    rng = np.random.default_rng(seed)
    features = 2 * SIZE + 1
    return {
        "coef": rng.standard_normal(features).astype(np.float32),
        "intercept": np.float32(0.25),
        "scaler_mean": rng.standard_normal(features).astype(np.float32),
        "scaler_scale": (0.5 + rng.random(features)).astype(np.float32),
    }


def reference_score(a, b, tensors, floor=1e-12):
    """The published usage of the readout, one pair at a time."""
    product = a * b
    cosine = product.sum() / np.maximum(np.float32(floor), np.linalg.norm(a) * np.linalg.norm(b))
    features = np.concatenate((np.abs(a - b), product, [cosine]))
    features = (features - tensors["scaler_mean"]) / tensors["scaler_scale"]
    return 1 / (1 + np.exp(-float(features @ tensors["coef"] + tensors["intercept"])))


def test_readout_matches_the_published_usage_and_ignores_clip_order():
    tensors = weights()
    readout = TwoClipReadout.from_config(config(), tensors)
    assert (readout.layer, readout.embedding_size) == (6, SIZE)
    rng = np.random.default_rng(1)
    a, b = rng.standard_normal((2, 5, SIZE)).astype(np.float32)
    scores = readout.score(a, b)
    expected = [reference_score(x, y, tensors) for x, y in zip(a, b, strict=True)]
    np.testing.assert_allclose(scores, expected, rtol=1e-5)
    np.testing.assert_array_equal(readout.score(b, a), scores)
    assert readout.threshold("pt") == 0.3 and readout.threshold("de") is None
    assert readout.threshold(None) is None


def test_indexed_pairs_score_each_embedding_once():
    readout = TwoClipReadout.from_config(config(), weights())
    rows = np.random.default_rng(2).standard_normal((3, SIZE)).astype(np.float32)
    scores = readout.score_indexed(rows, [[0, 1], [0, 2], [2, 2]])
    np.testing.assert_allclose(scores, readout.score(rows[[0, 0, 2]], rows[[1, 2, 2]]))
    assert readout.score_indexed(rows, np.zeros((0, 2), dtype=np.int64)).shape == (0,)
    for pairs in ([[0, 3]], [[-1, 0]], [[0, 1, 2]], [[0.0, 1.0]]):
        with pytest.raises(ValueError, match="indices"):
            readout.score_indexed(rows, pairs)
    with pytest.raises(ValueError, match="size"):
        readout.score_indexed(rows[:, :2], [[0, 1]])
    with pytest.raises(ValueError, match="finite"):
        readout.score_indexed(np.full((2, SIZE), np.nan), [[0, 1]])


@pytest.mark.parametrize(
    "change",
    [
        {"layer": 0},
        {"embedding_size": 3},
        {"pair_features": ["absolute_difference"]},
        {"audio": {"samples_per_clip": 32000}},
        {"pooling": {"method": "max"}},
        {"readout": {"type": "mlp"}},
        {"positive_decision": "score > threshold"},
    ],
)
def test_unsupported_configurations_are_rejected(change):
    with pytest.raises(ValueError, match="configuration"):
        TwoClipReadout.from_config(config(**change), weights())


def test_malformed_tensors_are_rejected():
    for name, value in (
        ("coef", np.zeros(3, dtype=np.float32)),
        ("scaler_scale", np.zeros(2 * SIZE + 1, dtype=np.float32)),
        ("intercept", np.zeros(2, dtype=np.float32)),
    ):
        with pytest.raises(ValueError):
            TwoClipReadout.from_config(config(), {**weights(), name: value})


def test_pooling_rounds_frames_to_float16_and_averages_in_float32():
    frames = np.array([[1.0001, 2.0], [3.0, 4.0]], dtype=np.float32)
    pooled = pool_clip_frames(frames)
    assert pooled.dtype == np.float32
    np.testing.assert_array_equal(pooled, frames.astype(np.float16).astype(np.float32).mean(0))
    with pytest.raises(ValueError):
        pool_clip_frames(np.zeros((0, 2)))


def test_clips_must_be_four_seconds():
    assert clip_audio(np.zeros(CLIP_SAMPLES)).dtype == np.float32
    pcm = np.full(CLIP_SAMPLES, -16384, dtype=np.int16)
    np.testing.assert_array_equal(clip_audio(pcm), np.full(CLIP_SAMPLES, -0.5, dtype=np.float32))
    for clip in (np.zeros(CLIP_SAMPLES - 1), np.full(CLIP_SAMPLES, np.inf)):
        with pytest.raises(ValueError, match="4 s"):
            clip_audio(clip)


def test_readout_files_are_optional_in_a_model_revision(tmp_path, monkeypatch):
    from safetensors.numpy import save_file

    folder = tmp_path / "same_speaker_two_clip"
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps(config()))
    save_file({k: np.asarray(v) for k, v in weights().items()}, folder / "readout.safetensors")
    names = []

    def download(repo, name, revision):
        names.append(name)
        return str(tmp_path / name)

    monkeypatch.setattr("marimba.weights.hf_hub_download", download)
    paths = _two_clip_files("repo", "revision")
    assert names == [TWO_CLIP_CONFIG, "same_speaker_two_clip/readout.safetensors"]
    readout = TwoClipReadout.from_paths(paths)
    assert readout is not None and readout.layer == 6

    def missing(repo, name, revision):
        raise EntryNotFoundError(name)

    monkeypatch.setattr("marimba.weights.hf_hub_download", missing)
    assert _two_clip_files("repo", "revision") == {}
    assert TwoClipReadout.from_paths({}) is None
    (folder / "config.json").write_text(json.dumps(config(readout={"file": "../x"})))
    monkeypatch.setattr("marimba.weights.hf_hub_download", download)
    with pytest.raises(ValueError, match="weights file"):
        _two_clip_files("repo", "revision")


def tone(frequency, samples=CLIP_SAMPLES):
    t = np.arange(samples) / 16000
    return (0.2 * np.sin(2 * np.pi * frequency * t)).astype(np.float32)


def test_embeddings_are_reused_against_many_clips():
    model = FakeMarimba()
    embeddings = model.embed_clips([tone(220), tone(110), tone(220)], batch_size=2)
    assert embeddings.shape == (3, model.two_clip.embedding_size)
    scores = model.score_clip_pairs(embeddings, [(0, 2), (0, 1)])
    assert scores[0] > 0.5 > scores[1]
    assert model.embed_clips([]).shape == (0, 2)
    with pytest.raises(ValueError, match="batch_size"):
        model.embed_clips([tone(220)], batch_size=0)


def test_models_without_the_readout_refuse_it():
    model = Marimba(RuntimeInfo("fake", "cpu", "float32"))
    assert model.two_clip is None
    with pytest.raises(UnsupportedQuestion):
        model.embed_clips([tone(220)])
    with pytest.raises(UnsupportedQuestion):
        model.score_clip_pairs(np.zeros((1, 2)), [(0, 0)])


def test_fake_readout_is_half_at_half_the_voice_scale():
    readout = fake_two_clip_readout()
    score = readout.score(np.array([[0.0, 1.0]]), np.array([[0.5, 1.0]]))
    assert score[0] == pytest.approx(0.5)


@pytest.mark.real_model
def test_real_model_embeddings_match_the_published_usage():
    torch = pytest.importorskip("torch")
    model = Marimba.from_pretrained(backend="torch", device="cpu", dtype="float32")
    readout = model.two_clip
    assert readout is not None and readout.layer == 6 and readout.embedding_size == 896
    clips = [tone(frequency) for frequency in (140.0, 220.0, 140.0)]
    tower = model._engine.thinker.audio_tower
    extractor = model._engine.processor.feature_extractor
    expected = []
    for clip in clips:
        batch = extractor(
            clip,
            sampling_rate=16000,
            padding=True,
            return_attention_mask=True,
            return_tensors="pt",
        )
        length = int(batch.attention_mask[0].sum())
        frames = []
        handle = tower.layers[readout.layer - 1].register_forward_hook(
            lambda _module, _args, output, frames=frames: frames.append(output[0])
        )
        try:
            with torch.inference_mode():
                tower(batch.input_features[0, :, :length], feature_lens=torch.tensor([length]))
        finally:
            handle.remove()
        native = frames[0].reshape(-1, readout.embedding_size).half().float()
        expected.append((native.sum(dim=0) / len(native)).numpy())
    batched = model.embed_clips(clips)
    np.testing.assert_allclose(batched, np.stack(expected), atol=2e-2, rtol=2e-2)
    np.testing.assert_allclose(
        model.score_clip_pairs(batched, [(0, 1), (0, 2)]),
        readout.score(np.stack(expected)[[0, 0]], np.stack(expected)[[1, 2]]),
        atol=1e-3,
    )
