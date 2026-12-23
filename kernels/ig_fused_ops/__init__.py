"""vLLM plugin: fuse SiLU, multiply and FP8 block quantization on NVIDIA.

Three parts:

1. ``silu_mul_group_quant.cu``: the CUDA kernel.
2. ``ig.silu_mul_group_quant``: the kernel as a PyTorch operator.
3. ``SiluMulGroupQuantFusionPass``: rewrites the compiled FX graph to use it.

vLLM loads ``register`` through its plugin entry point in every process, so
vLLM itself is not modified. Set ``IG_FUSED_OPS=0`` to turn the plugin off.
"""

from __future__ import annotations

import ctypes
import hashlib
import logging
import operator
import os
from pathlib import Path

import torch
from torch import fx

logger = logging.getLogger("vllm.ig_fused_ops")

GROUP_SIZE = 128
_LIBRARY = Path(__file__).with_name("libig_fused_ops.so")
_kernel = None
_ops = torch.library.Library("ig", "DEF")
_ops.define("silu_mul_group_quant(Tensor x) -> (Tensor, Tensor)")


def _allocate(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    rows, d = x.shape[0], x.shape[-1] // 2
    q = torch.empty((rows, d), device=x.device, dtype=torch.float8_e4m3fn)
    # Column-major scales: the layout the CUTLASS block-scaled GEMM reads.
    scale = torch.empty((d // GROUP_SIZE, rows), device=x.device, dtype=torch.float32)
    return q, scale.permute(-1, -2)


def _silu_mul_group_quant(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    global _kernel
    if _kernel is None:
        _kernel = ctypes.CDLL(str(_LIBRARY)).ig_silu_mul_group_quant
        _kernel.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int64, ctypes.c_int, ctypes.c_void_p]
    if x.dtype != torch.bfloat16 or x.dim() != 2 or not x.is_contiguous():
        raise ValueError(f"expected a contiguous 2-D BF16 tensor, got {x.dtype} {tuple(x.shape)}")
    q, scale = _allocate(x)
    stream = torch.cuda.current_stream(x.device).cuda_stream
    status = _kernel(
        x.data_ptr(), q.data_ptr(), scale.data_ptr(), x.shape[0], x.shape[1] // 2, stream
    )
    if status:
        raise RuntimeError(f"silu_mul_group_quant failed with CUDA error {status}")
    return q, scale


_ops.impl("silu_mul_group_quant", _silu_mul_group_quant, "CUDA")
_ops.impl("silu_mul_group_quant", _allocate, "Meta")


def _is_call(node: object, target: object) -> bool:
    return isinstance(node, fx.Node) and node.op == "call_function" and node.target == target


def _match_swiglu(y: object) -> fx.Node | None:
    """Return ``x`` if ``y`` is ``silu(x[:, :d]) * x[:, d:]``, else ``None``.

    After decomposition, silu is: to float32, ``v * sigmoid(v)``, to BF16.
    Every value in between must have no other user, or it would still be needed.
    """
    aten, to_dtype = torch.ops.aten, torch.ops.prims.convert_element_type.default
    if not _is_call(y, aten.mul.Tensor):
        return None
    silu, up = y.args
    if not (_is_call(silu, to_dtype) and silu.args[1] == torch.bfloat16 and len(silu.users) == 1):
        return None
    product = silu.args[0]
    if not (_is_call(product, aten.mul.Tensor) and len(product.users) == 1):
        return None
    wide, sigmoid = product.args
    if not (_is_call(sigmoid, aten.sigmoid.default) and sigmoid.args[0] is wide):
        return None
    if not (_is_call(wide, to_dtype) and wide.args[1] == torch.float32 and len(wide.users) == 2):
        return None
    gate = wide.args[0]
    if not (_is_call(gate, aten.slice.Tensor) and _is_call(up, aten.slice.Tensor)):
        return None
    x, dim, start, middle = gate.args[:4]
    if up.args[0] is not x or (dim, start) != (1, 0) or tuple(up.args[1:3]) != (1, middle):
        return None
    if up.args[3] < 2 * middle or middle % GROUP_SIZE != 0:
        return None
    return x


def fuse(graph: fx.Graph) -> int:
    """Rewrite every match in place and return how many there were."""
    functionalized = torch.ops.higher_order.auto_functionalized
    quant = torch.ops._C.per_token_group_fp8_quant.default
    count = 0
    for node in list(graph.nodes):
        if not (_is_call(node, functionalized) and node.args[0] == quant):
            continue
        options = node.kwargs
        if (
            options["group_size"] != GROUP_SIZE
            or options["scale_ue8m0"]
            or not options["dummy_is_scale_transposed"]
            or options["dummy_is_tma_aligned"]
            or len(options["input"].users) != 1
            or any(user.target is not operator.getitem for user in node.users)
        ):
            continue
        x = _match_swiglu(options["input"])
        if x is None:
            continue
        with graph.inserting_before(node):
            fused = graph.call_function(torch.ops.ig.silu_mul_group_quant.default, (x,))
            outputs = [graph.call_function(operator.getitem, (fused, i)) for i in (0, 1)]
        for user in list(node.users):
            # auto_functionalized returns (None, output_q, output_s).
            user.replace_all_uses_with(outputs[user.args[1] - 1])
            graph.erase_node(user)
        graph.erase_node(node)
        count += 1
    if count:
        graph.eliminate_dead_code()
    return count


def register() -> None:
    """Entry point ``vllm.general_plugins``. Safe to call more than once."""
    if os.getenv("IG_FUSED_OPS", "1") == "0":
        return
    from vllm.compilation.passes import pass_manager
    from vllm.compilation.passes.vllm_inductor_pass import VllmInductorPass

    if getattr(pass_manager.PostGradPassManager, "_ig_fused_ops", False):
        return

    class SiluMulGroupQuantFusionPass(VllmInductorPass):
        def uuid(self) -> str:
            # Part of the key of Inductor's compile cache. The default covers
            # only this class, so a change to fuse() would reuse old graphs.
            return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

        def __call__(self, graph: fx.Graph) -> None:
            count = fuse(graph)
            if count:
                logger.info("ig_fused_ops: fused %d SiLU-mul-quant pattern(s)", count)

    configure = pass_manager.PostGradPassManager.configure

    def configure_with_fusion(self, config) -> None:
        configure(self, config)
        self.add(SiluMulGroupQuantFusionPass(config))

    pass_manager.PostGradPassManager.configure = configure_with_fusion
    pass_manager.PostGradPassManager._ig_fused_ops = True
