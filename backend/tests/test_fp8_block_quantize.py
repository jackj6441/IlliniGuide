import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

from scripts.fp8_block_quantize import (  # noqa: E402
    FP8_MAX,
    convert,
    dequantize_block,
    patch_config,
    quantize_block,
    quantize_state,
    should_quantize,
)


def test_round_trip_error_is_small():
    torch.manual_seed(0)
    weight = torch.randn(256, 384) * 0.02
    fp8, scale = quantize_block(weight, block=128)
    assert fp8.dtype == torch.float8_e4m3fn
    assert scale.shape == (2, 3)
    rel = (dequantize_block(fp8, scale, 128) - weight).norm() / weight.norm()
    assert rel < 0.05  # e4m3 has a 3-bit mantissa: a few percent error


def test_outlier_only_hurts_its_own_block():
    weight = torch.full((256, 256), 0.01)
    weight[0, 0] = 100.0  # one huge outlier in block (0, 0)
    fp8, scale = quantize_block(weight, block=128)
    restored = dequantize_block(fp8, scale, 128)
    # The other three blocks keep their own scale and stay accurate.
    assert torch.allclose(restored[128:, 128:], weight[128:, 128:], rtol=0.07)
    assert scale[0, 0] == pytest.approx(100.0 / FP8_MAX)


def test_shapes_not_multiple_of_block_are_padded():
    weight = torch.randn(130, 70)
    fp8, scale = quantize_block(weight, block=64)
    assert fp8.shape == (130, 70)
    assert scale.shape == (3, 2)


def test_rejects_non_2d():
    with pytest.raises(ValueError):
        quantize_block(torch.randn(4))


def test_only_decoder_projections_are_quantized():
    assert should_quantize("model.layers.0.self_attn.q_proj.weight", torch.zeros(2, 2))
    assert should_quantize("model.layers.3.mlp.down_proj.weight", torch.zeros(2, 2))
    assert not should_quantize("model.layers.0.self_attn.q_proj.bias", torch.zeros(2))
    assert not should_quantize("model.embed_tokens.weight", torch.zeros(2, 2))
    assert not should_quantize("lm_head.weight", torch.zeros(2, 2))
    assert not should_quantize("model.layers.0.input_layernorm.weight", torch.zeros(2))


def test_quantize_state_adds_scale_tensors():
    state = {
        "model.layers.0.mlp.up_proj.weight": torch.randn(128, 128),
        "model.norm.weight": torch.ones(128),
    }
    out = quantize_state(state, block=128)
    assert out["model.layers.0.mlp.up_proj.weight"].dtype == torch.float8_e4m3fn
    assert out["model.layers.0.mlp.up_proj.weight_scale_inv"].shape == (1, 1)
    assert out["model.norm.weight"] is state["model.norm.weight"]


def test_patch_config_matches_qwen3_fp8_format():
    cfg = patch_config({"model_type": "qwen2"}, block=128)
    assert cfg["quantization_config"]["weight_block_size"] == [128, 128]
    assert cfg["quantization_config"]["activation_scheme"] == "dynamic"
    assert cfg["model_type"] == "qwen2"


def test_convert_writes_checkpoint(tmp_path):
    from safetensors.torch import load_file, save_file

    src = tmp_path / "src"
    src.mkdir()
    save_file(
        {"model.layers.0.self_attn.o_proj.weight": torch.randn(128, 128).to(torch.bfloat16)},
        str(src / "model.safetensors"),
    )
    (src / "config.json").write_text(json.dumps({"model_type": "qwen2"}))
    (src / "tokenizer.json").write_text("{}")

    result = convert(src, tmp_path / "dst", block=128)

    assert result == {"shards": 1, "quantized_tensors": 1}
    tensors = load_file(str(tmp_path / "dst" / "model.safetensors"))
    assert tensors["model.layers.0.self_attn.o_proj.weight"].dtype == torch.float8_e4m3fn
    assert (tmp_path / "dst" / "tokenizer.json").exists()
    cfg = json.loads((tmp_path / "dst" / "config.json").read_text())
    assert cfg["quantization_config"]["quant_method"] == "fp8"


def test_convert_requires_safetensors(tmp_path):
    with pytest.raises(FileNotFoundError):
        convert(tmp_path, tmp_path / "dst")
