"""PT2E quantization for the TFLite Micro rows (docs/EXPERIMENT_PLAN.md §0.2 T1/T2), shared by the
smoke test and the real quantize jobs so both run exactly the same code.

    from tools.train import pt2e
    m = pt2e.prepare(model, sample, per_channel=True, qat=False)   # export + observers / fake-quant
    ... calibrate (PTQ) or train (QAT) ...
    q = pt2e.convert(m, qat=False)                                   # q/dq graph
    pt2e.to_tflite(q, sample_nhwc, per_channel=True, qat=False, path=...)   # int8 .tflite (NHWC in/out)

Two fixes for the pinned versions (torch 2.10, torchao 0.18, litert-torch 0.10):
  * torch.export pins the batch size it saw; models are exported with a dynamic batch dimension so
    calibration and QAT can use batches (deployment is batch 1 either way).
  * torch 2.10's torch.export.export only accepts nn.Module, but torchao's pattern helper
    (_get_aten_graph_module_for_pattern), used by litert-torch's conv+BN QAT annotator, passes plain
    pattern functions. install() wraps such functions in a module first. It changes nothing about
    what is quantized or how.
"""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

_installed = False


class _FunctionModule(nn.Module):
    def __init__(self, fn) -> None:
        super().__init__()
        self.fn = fn

    def forward(self, *args, **kwargs):
        return self.fn(*args, **kwargs)


def install() -> None:
    global _installed
    if _installed:
        return
    import importlib

    from torchao.quantization.pt2e import utils as ao_utils

    original = ao_utils._get_aten_graph_module_for_pattern

    def wrapped(pattern, *args, **kwargs):
        if not isinstance(pattern, nn.Module):
            pattern = _FunctionModule(pattern)
        return original(pattern, *args, **kwargs)

    # Every module that imported the helper by name gets the wrapped one
    for name in ("torchao.quantization.pt2e.utils", "torchao.quantization.pt2e.qat_utils",
                 "litert_torch.quantize.pt2e_quantizer_utils"):
        try:
            module = importlib.import_module(name)
        except ImportError:
            continue
        if getattr(module, "_get_aten_graph_module_for_pattern", None) is original:
            module._get_aten_graph_module_for_pattern = wrapped
    _installed = True


def quantizer(per_channel: bool, qat: bool):
    from litert_torch.quantize import pt2e_quantizer

    class Quantizer(pt2e_quantizer.PT2EQuantizer):
        def annotate(self, model):
            model = super().annotate(model)
            complete_annotation(model, self.global_config)
            return model

    return Quantizer().set_global(
        pt2e_quantizer.get_symmetric_quantization_config(is_per_channel=per_channel, is_qat=qat))


def complete_annotation(gm, config) -> int:
    """Re-apply litert's add / mul / cat / max-pool rules by ATen op, and share the input's
    quantization through nearest-neighbour upsampling. litert finds those ops through
    get_source_partitions (node.meta["source_fn_stack"]), which torch 2.10's export no longer fills,
    so they were left unannotated and converted as float kernels (export-check, 2026-12-01: SCRFD's
    FPN adds and resize ran in float). The quantization specs are litert's own; only the lookup changes.
    Returns how many nodes it annotated."""
    from litert_torch.quantize.pt2e_quantizer_utils import get_input_act_qspec, get_output_act_qspec
    from torchao.quantization.pt2e.quantizer import QuantizationAnnotation, SharedQuantizationSpec

    aten = torch.ops.aten
    # Out-of-place only: in-place adds in a QAT graph are BN bookkeeping (num_batches_tracked += 1)
    elementwise = {aten.add.Tensor, aten.mul.Tensor}
    shared = {aten.max_pool2d.default, aten.upsample_nearest2d.vec, aten.upsample_nearest2d.default}

    def annotated_output(n) -> bool:
        a = n.meta.get("quantization_annotation") if isinstance(n, torch.fx.Node) else None
        return a is not None and a.output_qspec is not None

    def activation(n) -> bool:
        """A float tensor computed by the network (not a parameter, buffer or scalar), like the
        user-level operands litert's annotators match."""
        if not isinstance(n, torch.fx.Node) or n.op == "get_attr":
            return False
        val = n.meta.get("val")
        return isinstance(val, torch.Tensor) and val.is_floating_point()

    count = 0
    for node in gm.graph.nodes:              # topological: producers are annotated first
        if node.op != "call_function" or node.meta.get("quantization_annotation") is not None:
            continue
        if node.target in elementwise:
            inputs = list(node.args[:2])
            if len(inputs) != 2 or not all(activation(a) for a in inputs):
                continue
            node.meta["quantization_annotation"] = QuantizationAnnotation(
                input_qspec_map={a: get_input_act_qspec(config) for a in inputs},
                output_qspec=get_output_act_qspec(config), _annotated=True)
        elif node.target == aten.cat.default:
            inputs = [a for a in node.args[0] if isinstance(a, torch.fx.Node)]
            share = SharedQuantizationSpec((inputs[0], node))
            node.meta["quantization_annotation"] = QuantizationAnnotation(
                input_qspec_map={inputs[0]: get_input_act_qspec(config), **{a: share for a in inputs[1:]}},
                output_qspec=share, _annotated=True)
        elif node.target in shared and annotated_output(node.args[0]):
            # Input and output share the input's quantization (litert's max-pool rule)
            share = SharedQuantizationSpec(node.args[0])
            node.meta["quantization_annotation"] = QuantizationAnnotation(
                input_qspec_map={node.args[0]: share}, output_qspec=share, _annotated=True)
        else:
            continue
        count += 1
    return count


def export(model: nn.Module, sample: torch.Tensor) -> nn.Module:
    # A size-1 sample dimension is specialised to the constant 1, so trace with a batch of 2
    if sample.shape[0] == 1:
        sample = sample.repeat(2, *([1] * (sample.dim() - 1)))
    batch = torch.export.Dim("batch", min=1, max=256)
    return torch.export.export(model, (sample,), dynamic_shapes=({0: batch},)).module()


def prepare(model: nn.Module, sample: torch.Tensor, per_channel: bool, qat: bool) -> nn.Module:
    """T1: observers (PTQ) on the eval-mode model. T2: fake-quant with simulated BN folding (QAT) on
    the train-mode model."""
    from torchao.quantization.pt2e import quantize_pt2e

    install()
    q = quantizer(per_channel, qat)
    if qat:
        return quantize_pt2e.prepare_qat_pt2e(export(model.train(), sample), q)
    return quantize_pt2e.prepare_pt2e(export(model.eval(), sample), q)


def to_eval(m: nn.Module) -> nn.Module:
    """QAT graph -> inference behaviour (BN uses running statistics, dropout off)."""
    from torchao.quantization.pt2e import quantize_pt2e

    fn = getattr(quantize_pt2e, "move_exported_model_to_eval", None)
    if fn is None:
        from torchao.quantization.pt2e import move_exported_model_to_eval as fn
    return fn(m)


def freeze_observers(m: nn.Module) -> None:
    """Stop range updates (QAT after the planned epoch): fake-quant keeps its current scales."""
    from torchao.quantization.pt2e import fake_quantize

    m.apply(fake_quantize.disable_observer)


def freeze_bn_stats(m: nn.Module) -> None:
    """Stop BN running-statistics updates in a QAT graph (the planned epoch): BN switches to its
    inference form (running statistics) while the rest keeps training. torchao's own rewrite."""
    from torchao.quantization.pt2e import export_utils

    install()
    export_utils._replace_batchnorm(m, train_to_eval=True)


def convert(m: nn.Module, qat: bool) -> nn.Module:
    from torchao.quantization.pt2e import quantize_pt2e

    if qat:
        m = to_eval(m)
    return quantize_pt2e.convert_pt2e(m, fold_quantize=False)


def to_tflite(q: nn.Module, sample_nhwc: torch.Tensor, per_channel: bool, qat: bool, path) -> bytes:
    """q/dq graph -> int8 .tflite with NHWC input and outputs (the camera frame is HWC; TFLM is NHWC).

    The quantizer must be handed to the converter again (QuantConfig): without it litert-torch keeps
    the QUANTIZE/DEQUANTIZE pairs around float kernels and float32 weights instead of lowering them
    to int8 kernels (found by the smoke test, 2026-11-29)."""
    import litert_torch
    from litert_torch.quantize.quant_config import QuantConfig

    outputs = list(range(len(q(sample_nhwc.permute(0, 3, 1, 2)))))
    nhwc = litert_torch.to_channel_last_io(q, args=[0], outputs=outputs)
    edge = litert_torch.convert(nhwc, (sample_nhwc,), quant_config=QuantConfig(pt2e_quantizer=quantizer(per_channel, qat)))
    edge.export(str(path))
    return Path(path).read_bytes()
