import json

import pytest

from scripts.capacity_model import (
    GIB,
    ModelShape,
    decode_floor_ms,
    kv_token_capacity,
    main,
)

# Values copied from the public Hugging Face config.json files.
QWEN25_3B = {
    "model_type": "qwen2", "hidden_size": 2048, "num_hidden_layers": 36,
    "num_attention_heads": 16, "num_key_value_heads": 2,
    "intermediate_size": 11008, "vocab_size": 151936, "tie_word_embeddings": True,
}
QWEN25_7B = {
    "model_type": "qwen2", "hidden_size": 3584, "num_hidden_layers": 28,
    "num_attention_heads": 28, "num_key_value_heads": 4,
    "intermediate_size": 18944, "vocab_size": 152064, "tie_word_embeddings": False,
}
QWEN3_8B = {
    "model_type": "qwen3", "hidden_size": 4096, "num_hidden_layers": 36,
    "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128,
    "intermediate_size": 12288, "vocab_size": 151936, "tie_word_embeddings": False,
}


@pytest.mark.parametrize(
    "cfg, expected_billion",
    [(QWEN25_3B, 3.09), (QWEN25_7B, 7.62), (QWEN3_8B, 8.19)],
)
def test_parameter_count_matches_published_model_size(cfg, expected_billion) -> None:
    assert ModelShape.from_config(cfg).total_params() / 1e9 == pytest.approx(
        expected_billion, abs=0.01
    )


def test_kv_bytes_per_token_reflects_gqa_and_dtype() -> None:
    assert ModelShape.from_config(QWEN25_3B).kv_bytes_per_token("bf16") == 36_864
    assert ModelShape.from_config(QWEN25_7B).kv_bytes_per_token("bf16") == 57_344
    assert ModelShape.from_config(QWEN3_8B).kv_bytes_per_token("bf16") == 147_456
    assert ModelShape.from_config(QWEN3_8B).kv_bytes_per_token("fp8") == 73_728


def test_fp8_and_awq_shrink_linear_weights_but_not_embeddings() -> None:
    shape = ModelShape.from_config(QWEN25_7B)
    bf16, fp8, awq = (shape.weight_bytes(s) / GIB for s in ("bf16", "fp8", "awq_int4"))
    assert bf16 == pytest.approx(14.19, abs=0.05)
    assert 7.5 < fp8 < 8.5  # ~half of linear weights, embeddings/lm_head stay bf16
    assert awq < fp8


def test_kv_capacity_matches_vllm_reported_tokens_when_overhead_is_measured() -> None:
    # vLLM 0.19 on the 16 GiB MIG slice reported 228,832 KV tokens for
    # Qwen2.5-3B BF16 at --gpu-memory-utilization 0.90.
    shape = ModelShape.from_config(QWEN25_3B)
    cap = kv_token_capacity(
        shape, scheme="bf16", kv_dtype="bf16", mem_gib=16.0, util=0.90, overhead_gib=0.79,
    )
    assert cap == pytest.approx(228_832, rel=0.01)


def test_7b_bf16_does_not_fit_a_16gib_slice() -> None:
    shape = ModelShape.from_config(QWEN25_7B)
    assert kv_token_capacity(
        shape, scheme="bf16", kv_dtype="bf16", mem_gib=16.0, util=0.90, overhead_gib=0.8,
    ) == 0
    assert kv_token_capacity(
        shape, scheme="fp8", kv_dtype="bf16", mem_gib=16.0, util=0.90, overhead_gib=0.8,
    ) > 50_000


def test_decode_floor_grows_with_batch_only_through_kv_reads() -> None:
    shape = ModelShape.from_config(QWEN25_3B)
    one = decode_floor_ms(shape, scheme="bf16", kv_dtype="bf16", batch=1, context=1000, bandwidth_gbs=600)
    many = decode_floor_ms(shape, scheme="bf16", kv_dtype="bf16", batch=64, context=1000, bandwidth_gbs=600)
    weights_only = shape.decode_weight_bytes("bf16") / 600e9 * 1000
    assert one == pytest.approx(weights_only + 1000 * 36_864 / 600e9 * 1000)
    # 64x the sequences costs far less than 64x the time: weights are shared.
    assert many < 64 * one
    assert many > one


def test_cli_prints_table(tmp_path, capsys) -> None:
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps(QWEN3_8B))
    assert main([str(cfg), "--batch", "1,8"]) == 0
    out = capsys.readouterr().out
    assert "GQA ratio=4" in out
    assert "| fp8 | fp8 |" in out
