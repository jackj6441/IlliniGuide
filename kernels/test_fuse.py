"""Tests for the graph rewrite. They need PyTorch, but no GPU and no vLLM.

    python -m pytest kernels/test_fuse.py
"""

import operator
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
from torch import fx  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import ig_fused_ops  # noqa: E402

if not hasattr(torch.ops._C, "per_token_group_fp8_quant"):
    # vLLM's operator, declared without an implementation.
    _vllm = torch.library.Library("_C", "FRAGMENT")
    _vllm.define(
        "per_token_group_fp8_quant(Tensor input, Tensor(a!) output_q, Tensor(b!) output_s, "
        "int group_size, float eps, float fp8_min, float fp8_max, bool scale_ue8m0, "
        "bool dummy_is_scale_transposed, bool dummy_is_tma_aligned) -> ()"
    )

ATEN = torch.ops.aten
TO = torch.ops.prims.convert_element_type.default
FUSED = torch.ops.ig.silu_mul_group_quant.default
D = 256


def build_graph(*, middle=D, gate_start=0, extra_user=False, **quant_options) -> fx.Graph:
    """The graph that vLLM hands to its passes for a SwiGLU MLP."""
    graph = fx.Graph()
    call = graph.call_function
    x = graph.placeholder("x")
    q, s = graph.placeholder("q"), graph.placeholder("s")
    gate = call(ATEN.slice.Tensor, (x, 1, gate_start, middle))
    wide = call(TO, (gate, torch.float32))
    sigmoid = call(ATEN.sigmoid.default, (wide,))
    silu = call(TO, (call(ATEN.mul.Tensor, (wide, sigmoid)), torch.bfloat16))
    up = call(ATEN.slice.Tensor, (x, 1, middle, sys.maxsize))
    y = call(ATEN.mul.Tensor, (silu, up))
    options = {
        "group_size": 128, "eps": 1e-10, "fp8_min": -448.0, "fp8_max": 448.0,
        "scale_ue8m0": False, "dummy_is_scale_transposed": True, "dummy_is_tma_aligned": False,
    } | quant_options
    quant = call(
        torch.ops.higher_order.auto_functionalized,
        (torch.ops._C.per_token_group_fp8_quant.default,),
        {"input": y, "output_q": q, "output_s": s, **options},
    )
    outputs = (call(operator.getitem, (quant, 1)), call(operator.getitem, (quant, 2)))
    graph.output((*outputs, y) if extra_user else outputs)
    return graph


def calls(graph: fx.Graph, target: object) -> list[fx.Node]:
    return [node for node in graph.nodes if node.target == target]


def test_the_pattern_becomes_one_operator() -> None:
    graph = build_graph()

    assert ig_fused_ops.fuse(graph) == 1

    graph.lint()
    (fused,) = calls(graph, FUSED)
    assert [arg.name for arg in fused.args] == ["x"]
    assert not calls(graph, ATEN.mul.Tensor)
    assert not calls(graph, torch.ops.higher_order.auto_functionalized)
    # Output order must stay (values, scales).
    (output,) = [node for node in graph.nodes if node.op == "output"]
    assert [item.args for item in output.args[0]] == [(fused, 0), (fused, 1)]


@pytest.mark.parametrize(
    "difference",
    [
        {"extra_user": True},  # someone still needs the product itself
        {"group_size": 64},
        {"scale_ue8m0": True},
        {"dummy_is_scale_transposed": False},
        {"dummy_is_tma_aligned": True},
        {"middle": 200},  # not a whole number of groups
        {"gate_start": 1},  # not the first half
    ],
)
def test_anything_else_is_left_alone(difference) -> None:
    graph = build_graph(**difference)
    before = [node.name for node in graph.nodes]

    assert ig_fused_ops.fuse(graph) == 0
    assert [node.name for node in graph.nodes] == before


def test_shapes_and_scale_layout() -> None:
    x = torch.empty(5, 2 * D, dtype=torch.bfloat16, device="meta")

    q, scale = torch.ops.ig.silu_mul_group_quant(x)

    assert (q.shape, q.dtype) == ((5, D), torch.float8_e4m3fn)
    assert scale.shape == (5, D // 128)
    assert scale.stride() == (1, 5)  # column-major, as the CUTLASS GEMM reads it
