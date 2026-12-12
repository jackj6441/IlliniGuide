import json
import math

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

from scripts.kv_scale_calibrate import (  # noqa: E402
    FP8_MAX,
    SCALE_SHARD,
    load_prompts,
    rope_safe_amax,
    scale_tensors,
    scales_from_amax,
    write_scaled_checkpoint,
)


def rotate(x: torch.Tensor, theta: float) -> torch.Tensor:
    """HF-style RoPE on one head: pairs (i, i + d/2) rotated by theta."""
    half = x.shape[-1] // 2
    a, b = x[..., :half], x[..., half:]
    return torch.cat([a * math.cos(theta) - b * math.sin(theta), a * math.sin(theta) + b * math.cos(theta)], -1)


def test_rope_bound_covers_every_rotation():
    torch.manual_seed(0)
    x = torch.randn(10, 2, 8)  # tokens, heads, head_dim
    bound = rope_safe_amax(x, head_dim=8)
    for theta in torch.linspace(0, 2 * math.pi, 50):
        assert rotate(x, float(theta)).abs().max() <= bound + 1e-5


def test_rope_bound_is_pair_norm():
    x = torch.tensor([[3.0, 0.0, 4.0, 0.0]])  # pair (3, 4) has norm 5
    assert rope_safe_amax(x, head_dim=4) == pytest.approx(5.0)


def test_rope_bound_accepts_flat_projection_output():
    x = torch.zeros(1, 3, 16)  # [batch, tokens, heads*head_dim]
    x[0, 1, 5] = 2.0
    assert rope_safe_amax(x, head_dim=8) == pytest.approx(2.0)


def test_scales_map_amax_to_fp8_range():
    scales = scales_from_amax({0: {"k": 448.0, "v": 4.48}}, headroom=1.0)
    assert scales[0]["k"] == pytest.approx(1.0)
    assert scales[0]["v"] == pytest.approx(0.01)


def test_headroom_enlarges_scale_and_zero_is_guarded():
    scales = scales_from_amax({0: {"k": 448.0, "v": 0.0}}, headroom=1.25)
    assert scales[0]["k"] == pytest.approx(1.25)
    assert scales[0]["v"] > 0


def test_headroom_below_one_rejected():
    with pytest.raises(ValueError):
        scales_from_amax({0: {"k": 1.0}}, headroom=0.9)


def test_tensor_names_match_vllm_fp8_config():
    tensors = scale_tensors({3: {"k": 0.5, "v": 0.25}})
    assert set(tensors) == {
        "model.layers.3.self_attn.k_proj.output_scale",
        "model.layers.3.self_attn.v_proj.output_scale",
    }
    assert tensors["model.layers.3.self_attn.k_proj.output_scale"].dim() == 0


def _make_checkpoint(directory, with_index: bool):
    from safetensors.torch import save_file

    directory.mkdir()
    save_file({"model.norm.weight": torch.ones(4)}, str(directory / "model.safetensors"))
    (directory / "config.json").write_text(json.dumps({"model_type": "qwen2"}))
    if with_index:
        index = {"metadata": {}, "weight_map": {"model.norm.weight": "model.safetensors"}}
        (directory / "model.safetensors.index.json").write_text(json.dumps(index))


@pytest.mark.parametrize("with_index", [True, False])
def test_write_scaled_checkpoint(tmp_path, with_index):
    from safetensors.torch import load_file

    target = tmp_path / "fp8"
    _make_checkpoint(target, with_index)
    out = write_scaled_checkpoint(target, tmp_path / "cal", scale_tensors({0: {"k": 0.5, "v": 0.25}}))

    assert (out / "config.json").is_symlink()
    assert (out / "model.safetensors").is_symlink()
    index = json.loads((out / "model.safetensors.index.json").read_text())
    assert index["weight_map"]["model.norm.weight"] == "model.safetensors"
    assert index["weight_map"]["model.layers.0.self_attn.k_proj.output_scale"] == SCALE_SHARD
    scales = load_file(str(out / SCALE_SHARD))
    assert float(scales["model.layers.0.self_attn.v_proj.output_scale"]) == pytest.approx(0.25)
    # The original checkpoint is untouched.
    assert not (target / SCALE_SHARD).exists()


def test_write_requires_safetensors(tmp_path):
    with pytest.raises(FileNotFoundError):
        write_scaled_checkpoint(tmp_path, tmp_path / "out", {})


def test_load_prompts_offsets_past_quality_set(tmp_path):
    workload = tmp_path / "w.jsonl"
    workload.write_text("\n".join(json.dumps({"system": f"s{i}", "user": f"u{i}"}) for i in range(5)))
    prompts = load_prompts(workload, start=3, count=10)
    assert [p[1]["content"] for p in prompts] == ["u3", "u4"]
    with pytest.raises(ValueError):
        load_prompts(workload, start=9, count=1)


def test_fp8_max_constant():
    assert FP8_MAX == float(torch.finfo(torch.float8_e4m3fn).max)
