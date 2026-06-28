# Copyright 2024 The AI Edge Model Explorer Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Node statistics utilities for PyTorch ExportedProgram adapter.

Adapted from trace project's flops_ops.py and profiling.py to work with
ExportedProgram fake tensor metadata (shapes/dtypes) instead of real tensors.
"""

import datetime
import json
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch.fx.node import Node as FxNode

# ---- GPU hardware peak configurations (ported from trace project) ----

HARDWARE_CONFIGS: Dict[str, Dict[str, Any]] = {
    'nvidia-h100-sxm-80gb': {
        'hbm_bw_gb_per_sec': 3350,
        'peak_fp32_tflops': 67,
        'peak_bf16_tflops': 989,
        'peak_fp16_tflops': 989,
        'peak_fp8_tflops': 1979,
        'peak_int8_tflops': 1979,
    },
    'nvidia-h100-pcie-80gb': {
        'hbm_bw_gb_per_sec': 2048,
        'peak_fp32_tflops': 51,
        'peak_bf16_tflops': 756,
        'peak_fp16_tflops': 756,
        'peak_fp8_tflops': 1513,
        'peak_int8_tflops': 1513,
    },
    'nvidia-h800': {
        'hbm_bw_gb_per_sec': 3350,
        'peak_fp32_tflops': 67,
        'peak_bf16_tflops': 989,
        'peak_fp16_tflops': 989,
        'peak_fp8_tflops': 1979,
        'peak_int8_tflops': 1979,
    },
    'nvidia-a100-sxm-80gb': {
        'hbm_bw_gb_per_sec': 2039,
        'peak_fp32_tflops': 19.5,
        'peak_bf16_tflops': 312,
        'peak_fp16_tflops': 312,
        'peak_int8_tflops': 624,
    },
    'nvidia-a100-sxm-40gb': {
        'hbm_bw_gb_per_sec': 1555,
        'peak_fp32_tflops': 19.5,
        'peak_bf16_tflops': 312,
        'peak_fp16_tflops': 312,
        'peak_int8_tflops': 624,
    },
    'nvidia-h200-sxm': {
        'hbm_bw_gb_per_sec': 4800,
        'peak_fp32_tflops': 67,
        'peak_bf16_tflops': 989,
        'peak_fp16_tflops': 989,
        'peak_fp8_tflops': 1979,
        'peak_int8_tflops': 1979,
    },
    'nvidia-h20-sxm': {
        'hbm_bw_gb_per_sec': 4000,
        'peak_fp32_tflops': 37,
        'peak_bf16_tflops': 148,
        'peak_fp16_tflops': 148,
        'peak_fp8_tflops': 296,
        'peak_int8_tflops': 296,
    },
    'nvidia-v100-sxm-32gb': {
        'hbm_bw_gb_per_sec': 900,
        'peak_fp32_tflops': 15.7,
        'peak_fp16_tflops': 112,
    },
}

DEFAULT_HARDWARE = HARDWARE_CONFIGS['nvidia-h100-sxm-80gb']

DTYPE_TO_PEAK_KEY: Dict[str, str] = {
    'float32': 'peak_fp32_tflops',
    'float16': 'peak_fp16_tflops',
    'bfloat16': 'peak_bf16_tflops',
    'float8_e4m3fn': 'peak_fp8_tflops',
    'float8_e5m2': 'peak_fp8_tflops',
    'int8': 'peak_int8_tflops',
}


def _shape_numel(shape: torch.Size | Tuple[int, ...]) -> int:
  n = 1
  for d in shape:
    n *= d
  return n


_ELEMENT_SIZE_MAP = {
    torch.float64: 8,
    torch.float32: 4,
    torch.float16: 2,
    torch.bfloat16: 2,
    torch.int64: 8,
    torch.int32: 4,
    torch.int16: 2,
    torch.int8: 1,
    torch.uint8: 1,
    torch.bool: 1,
    torch.float8_e4m3fn: 1,
    torch.float8_e5m2: 1,
}


def _shape_element_size(dtype: torch.dtype) -> int:
  return _ELEMENT_SIZE_MAP.get(dtype, 4)


# ---- Core FLOPs helper functions (direct port from flops_ops.py) ----


def _flops_zero_core() -> int:
  return 0


def _flops_elemwise_core(result_shape: torch.Size) -> int:
  return _shape_numel(result_shape)


def _flops_matmul_core(
    t1_shape: torch.Size, t2_shape: torch.Size, out_shape: torch.Size
) -> int:
  def _reduce_dim(_s: torch.Size, is_first: bool) -> int:
    return _s[0] if len(_s) == 1 else _s[-1 if is_first else -2]

  reduce_dim = _reduce_dim(t1_shape, True)
  return (2 * reduce_dim - 1) * _shape_numel(out_shape)


def _flops_functional_convnd_core(
    bias: Optional[Any],
    groups: int,
    kernel_size: torch.Size,
    in_channels: int,
    out_shape: torch.Size,
) -> int:
  return (
      2 * _shape_numel(kernel_size) * in_channels - int(bias is None) * groups
  ) * _shape_numel(out_shape)


# ---- Shape-based FLOPs functions (adapted from FunctionFLOPs_*) ----


def _flops_zero(out_shape, in_shapes, kwargs):
  return _flops_zero_core()


def _flops_elemwise(out_shape, in_shapes, kwargs):
  return _flops_elemwise_core(out_shape)


def _flops_matmul(out_shape, in_shapes, kwargs):
  return _flops_matmul_core(in_shapes[0], in_shapes[1], out_shape)


def _flops_linear(out_shape, in_shapes, kwargs):
  # in_shapes[0]=input, in_shapes[1]=weight, in_shapes[2]=bias (optional)
  input_s = in_shapes[0]
  weight_s = in_shapes[1]
  # transpose last two dims of weight
  wt_shape = list(weight_s)
  wt_shape[-1], wt_shape[-2] = wt_shape[-2], wt_shape[-1]
  total = _flops_matmul_core(input_s, torch.Size(wt_shape), out_shape)
  if len(in_shapes) >= 3 or kwargs.get('bias') is not None:
    total += _flops_elemwise_core(out_shape)
  return total


def _flops_convnd(out_shape, in_shapes, kwargs):
  w_shape = in_shapes[1]
  kernel_size = w_shape[2:]
  in_channels = w_shape[1]
  bias = kwargs.get('bias')
  groups = kwargs.get('groups', 1)
  return _flops_functional_convnd_core(
      bias, groups, kernel_size, in_channels, out_shape
  )


def _flops_relu(out_shape, in_shapes, kwargs):
  return _shape_numel(out_shape)


def _flops_relu6(out_shape, in_shapes, kwargs):
  return 2 * _shape_numel(out_shape)


def _flops_leaky_relu(out_shape, in_shapes, kwargs):
  return 2 * _shape_numel(out_shape)


def _flops_hardsigmoid(out_shape, in_shapes, kwargs):
  return 4 * _shape_numel(out_shape)


def _flops_hardswish(out_shape, in_shapes, kwargs):
  return 5 * _shape_numel(out_shape)


def _flops_hardmish(out_shape, in_shapes, kwargs):
  return 5 * _shape_numel(out_shape)


def _flops_prelu(out_shape, in_shapes, kwargs):
  return 2 * _shape_numel(out_shape)


def _flops_elu(out_shape, in_shapes, kwargs):
  exp_cost = 1
  return (1 + exp_cost + 1 + 1) * _shape_numel(out_shape)


def _flops_selu(out_shape, in_shapes, kwargs):
  exp_cost = 1
  elu_flops = 1 + exp_cost + 1 + 1
  return (elu_flops + 1) * _shape_numel(out_shape)


def _flops_sigmoid(out_shape, in_shapes, kwargs):
  exp_cost = 1
  return (exp_cost + 1 + 1) * _shape_numel(out_shape)


def _flops_silu(out_shape, in_shapes, kwargs):
  exp_cost = 1
  sigmoid_flops = exp_cost + 1 + 1
  return (sigmoid_flops + 1) * _shape_numel(out_shape)


def _flops_tanh(out_shape, in_shapes, kwargs):
  exp_cost = 1
  return (2 * exp_cost + 1 + 1 + 1) * _shape_numel(out_shape)


def _flops_mish(out_shape, in_shapes, kwargs):
  exp_cost = 1
  log_cost = 1
  tanh_flops = 2 * exp_cost + 3
  softplus_flops = exp_cost + 1 + log_cost
  return (softplus_flops + tanh_flops + 1) * _shape_numel(out_shape)


def _flops_gelu(out_shape, in_shapes, kwargs):
  approximate = kwargs.get('approximate', None)
  if approximate == 'tanh':
    exp_cost = 1
    tanh_flops = 2 * exp_cost + 3
    return (2 + 1 + 1 + tanh_flops + 1 + 2) * _shape_numel(out_shape)
  else:
    erf_cost = 1
    sqrt_cost = 1
    return (erf_cost + sqrt_cost + 1 + 1 + 2) * _shape_numel(out_shape)


def _flops_softmax(out_shape, in_shapes, kwargs):
  input_shape = in_shapes[0]
  dim = kwargs.get('dim', -1)
  n = input_shape[dim]
  num_groups = _shape_numel(input_shape) // n
  exp_flops = _shape_numel(input_shape)
  sum_flops = (n - 1) * num_groups
  div_flops = _shape_numel(input_shape)
  return exp_flops + sum_flops + div_flops


def _flops_interpolate(out_shape, in_shapes, kwargs):
  input_shape = in_shapes[0]
  size = kwargs.get('size', None)
  if size is not None:
    if isinstance(size, (tuple, list)):
      p = 1
      for s in size:
        p *= s
      return int(p)
    else:
      return int(size)
  scale_factor = kwargs.get('scale_factor', None)
  flops = _shape_numel(input_shape)
  if isinstance(scale_factor, tuple) and len(scale_factor) == len(input_shape):
    p = 1
    for s in scale_factor:
      p *= s
    flops *= int(p)
  else:
    if isinstance(scale_factor, tuple):
      scale_factor = scale_factor[0]
    if scale_factor is not None:
      flops *= scale_factor ** len(input_shape)
  return int(flops)


# ---- FLOPs function mapping ----


FLOP_FN_MAP: Dict[str, Any] = {
    'getattr': _flops_zero,
    'getitem': _flops_zero,
    'mul': _flops_elemwise,
    '__mul__': _flops_elemwise,
    'truediv': _flops_elemwise,
    'sub': _flops_elemwise,
    'matmul': _flops_matmul,
    '__matmul__': _flops_matmul,
    'add': _flops_elemwise,
    '__add__': _flops_elemwise,
    'concat': _flops_zero,
    '_assert': _flops_zero,
    'eq': _flops_elemwise,
    'cat': _flops_zero,
    'linear': _flops_linear,
    'conv1d': _flops_convnd,
    'conv2d': _flops_convnd,
    'conv3d': _flops_convnd,
    'relu': _flops_relu,
    'relu6': _flops_relu6,
    'leaky_relu': _flops_leaky_relu,
    'hardsigmoid': _flops_hardsigmoid,
    'hardswish': _flops_hardswish,
    'hardmish': _flops_hardmish,
    'prelu': _flops_prelu,
    'elu': _flops_elu,
    'selu': _flops_selu,
    'sigmoid': _flops_sigmoid,
    'silu': _flops_silu,
    'swish': _flops_silu,
    'tanh': _flops_tanh,
    'mish': _flops_mish,
    'gelu': _flops_gelu,
    'softmax': _flops_softmax,
    'pad': _flops_zero,
    'floordiv': _flops_zero,
    'flip': _flops_zero,
    'interpolate': _flops_interpolate,
    'dropout': _flops_zero,
}


# ---- Fake tensor metadata helpers ----


def _get_fake_tensor_shapes(val: Any) -> List[torch.Size]:
  """Extract shape(s) from a node's meta['val'] (FakeTensor or nested)."""
  shapes = []
  if val is None:
    return shapes
  if isinstance(val, torch.Tensor):
    shapes.append(val.shape)
  elif isinstance(val, (tuple, list)):
    for v in val:
      shapes.extend(_get_fake_tensor_shapes(v))
  return shapes


def _get_fake_tensor_dtypes(val: Any) -> List[torch.dtype]:
  """Extract dtype(s) from a node's meta['val']."""
  dtypes = []
  if val is None:
    return dtypes
  if isinstance(val, torch.Tensor):
    if hasattr(val, 'dtype'):
      dtypes.append(val.dtype)
  elif isinstance(val, (tuple, list)):
    for v in val:
      dtypes.extend(_get_fake_tensor_dtypes(v))
  return dtypes


def get_op_name(target: Any) -> str:
  """Extract short op name from an FX node target.

  torch.ops.aten.linear.default -> 'linear'
  aten.linear.default -> 'linear'
  operator.mul -> 'mul'
  """
  if hasattr(target, '__name__'):
    op_name = target.__name__
    # Handle OpOverload names like 'conv2d.default' -> 'conv2d'
    if '.' in op_name:
      op_name = op_name.split('.')[0]
    return op_name
  name = str(target)
  if name.startswith('aten.'):
    parts = name[len('aten.') :].split('.')
    return parts[0] if parts else name
  if name.startswith('torch.ops.aten.'):
    parts = name[len('torch.ops.aten.') :].split('.')
    return parts[0] if parts else name
  if name.startswith('torch.ops.'):
    parts = name.split('.')
    if len(parts) >= 3:
      return parts[2]
  if name.startswith('operator.'):
    return name[len('operator.') :]
  if name.startswith('aten::'):
    return name[len('aten::') :]
  return name


def get_input_shapes(fx_node: FxNode) -> List[torch.Size]:
  """Get shapes of all input tensors from predecessor nodes' meta['val']."""
  shapes = []
  for input_node in fx_node.all_input_nodes:
    val = input_node.meta.get('val')
    if val is not None:
      shapes.extend(_get_fake_tensor_shapes(val))
  return shapes


def get_output_shapes(fx_node: FxNode) -> List[torch.Size]:
  """Get shapes of output tensors from fx_node.meta['val']."""
  val = fx_node.meta.get('val')
  if val is None:
    return []
  return _get_fake_tensor_shapes(val)


# ---- Public statistics collection functions ----


def collect_flops(fx_node: FxNode) -> str:
  """Compute FLOPs for an FX node from its fake tensor metadata."""
  op_name = get_op_name(fx_node.target)
  flops_fn = FLOP_FN_MAP.get(op_name)
  if flops_fn is None:
    return '0'

  out_shapes = get_output_shapes(fx_node)
  if not out_shapes:
    return '0'
  out_shape = out_shapes[0]

  in_shapes = get_input_shapes(fx_node)
  kwargs = dict(fx_node.kwargs) if fx_node.kwargs else {}

  try:
    flops = flops_fn(out_shape, in_shapes, kwargs)
    return str(flops)
  except Exception:
    return '0'


def collect_params(
    fx_node: FxNode,
    gm: torch.fx.GraphModule,
    ep: Any = None,
) -> str:
  """Count trainable parameters used by this node.

  For ExportedProgram graphs, parameters are placeholder nodes (lifted inputs).
  For regular FX tracing, parameters are get_attr nodes.
  """
  count = 0

  if ep is not None:
    param_set = set(ep.graph_signature.parameters)
    for input_node in fx_node.all_input_nodes:
      if input_node.op == 'placeholder':
        # Map the placeholder name to its target in state_dict
        for spec in ep.graph_signature.input_specs:
          if hasattr(spec.arg, 'name') and spec.arg.name == input_node.name:
            target = spec.target
            if target in param_set and target in ep.state_dict:
              tensor = ep.state_dict[target]
              if (
                  isinstance(tensor, torch.nn.Parameter)
                  and tensor.requires_grad
              ):
                count += tensor.numel()
            break
    return str(count)

  # Regular FX tracing: walk get_attr nodes through the module hierarchy.
  param_names = set()
  for input_node in fx_node.all_input_nodes:
    if input_node.op == 'get_attr':
      param_names.add(input_node.target)
  if not param_names:
    return '0'

  for name in param_names:
    try:
      obj = gm
      for part in name.split('.'):
        obj = getattr(obj, part)
      if isinstance(obj, torch.nn.Parameter) and obj.requires_grad:
        count += obj.numel()
    except Exception:
      pass
  return str(count)


def collect_read_bytes(fx_node: FxNode) -> str:
  """Compute bytes read (sum of input tensor sizes)."""
  total = 0
  for input_node in fx_node.all_input_nodes:
    val = input_node.meta.get('val')
    if val is None:
      continue
    shapes = _get_fake_tensor_shapes(val)
    dtypes = _get_fake_tensor_dtypes(val)
    for shape, dtype in zip(shapes, dtypes):
      total += _shape_numel(shape) * _shape_element_size(dtype)
  return str(total)


def collect_write_bytes(fx_node: FxNode) -> str:
  """Compute bytes written (sum of output tensor sizes)."""
  val = fx_node.meta.get('val')
  if val is None:
    return '0'
  shapes = _get_fake_tensor_shapes(val)
  dtypes = _get_fake_tensor_dtypes(val)
  total = 0
  for shape, dtype in zip(shapes, dtypes):
    total += _shape_numel(shape) * _shape_element_size(dtype)
  return str(total)


def collect_dtype(fx_node: FxNode) -> str:
  """Get dtype string from the first output fake tensor."""
  val = fx_node.meta.get('val')
  if val is None:
    return 'N/A'
  dtypes = _get_fake_tensor_dtypes(val)
  if dtypes and dtypes[0] is not None:
    return str(dtypes[0]).replace('torch.', '')
  return 'N/A'


def _safe_int(x):
  """Convert SymInt or other symbolic types to plain int."""
  try:
    return int(x)
  except Exception:
    return str(x)


def collect_input_shapes(fx_node: FxNode) -> str:
  """Get input tensor shapes as a JSON string."""
  shapes = get_input_shapes(fx_node)
  return json.dumps([[_safe_int(x) for x in s] for s in shapes])


def collect_output_shapes(fx_node: FxNode) -> str:
  """Get output tensor shapes as a JSON string."""
  shapes = get_output_shapes(fx_node)
  return json.dumps([[_safe_int(x) for x in s] for s in shapes])


def get_hardware_peak(dtype_str: str):
  """Get peak FLOPs and bandwidth for the given dtype.

  Tries to detect GPU via pynvml; falls back to default H100 config.
  Returns (peak_flops: float, peak_bandwidth: float).
  """
  hw_info = _get_hardware_info()
  peak_key = DTYPE_TO_PEAK_KEY.get(dtype_str, 'peak_fp16_tflops')

  hbm_bw_gb_per_sec = hw_info.get('hbm_bw_gb_per_sec', 3350)
  peak_tflops = hw_info.get(peak_key, 989)

  peak_flops = peak_tflops * 1e12
  peak_bandwidth = hbm_bw_gb_per_sec * 1e9
  return peak_flops, peak_bandwidth


def _get_hardware_info() -> Dict[str, Any]:
  """Detect GPU hardware info via pynvml; fall back to default."""
  try:
    import pynvml

    pynvml.nvmlInit()
    device_count = pynvml.nvmlDeviceGetCount()
    for i in range(device_count):
      handle = pynvml.nvmlDeviceGetHandleByIndex(i)
      name = pynvml.nvmlDeviceGetName(handle).replace(' ', '-').lower()
      if name in HARDWARE_CONFIGS:
        return HARDWARE_CONFIGS[name]
  except ImportError:
    pass
  except Exception:
    pass
  return DEFAULT_HARDWARE


def collect_bound_type(
    read_bytes: str, write_bytes: str, flops: str, dtype: str
) -> str:
  """Roofline model classification using detected hardware peak values."""
  try:
    r, w, f = int(read_bytes), int(write_bytes), int(flops)
  except (ValueError, TypeError):
    return 'unknown'

  peak_flops, peak_bandwidth = get_hardware_peak(dtype)
  machine_balance = peak_flops / peak_bandwidth
  total_bytes = r + w

  if total_bytes <= 0:
    return 'compute_bound' if f > 0 else 'unknown'

  ops_per_byte = f / total_bytes
  if ops_per_byte > machine_balance:
    return 'compute_bound'
  return 'memory_bound'


def _get_model_dtype(gm: torch.fx.GraphModule) -> str:
  """Infer model-wide dtype from first non-input node's output."""
  for node in gm.graph.nodes:
    if node.op == 'call_function':
      val = node.meta.get('val')
      if val is not None:
        dtypes = _get_fake_tensor_dtypes(val)
        if dtypes:
          return str(dtypes[0]).replace('torch.', '')
  return 'N/A'


# ---- Graph-level helpers ----


def _attr_key(attr: Any) -> str:
  """Get key from a KeyValue object or dict."""
  if hasattr(attr, 'key'):
    return attr.key
  if isinstance(attr, dict):
    return attr.get('key', '')
  return ''


def _attr_value(attr: Any) -> str:
  """Get value from a KeyValue object or dict."""
  if hasattr(attr, 'value'):
    return attr.value
  if isinstance(attr, dict):
    return attr.get('value', '')
  return ''


def _extract_batch_sizes(example_inputs: Any) -> str:
  """Extract batch_size from ep.example_inputs, e.g. 'args, kwargs' tuple.

  Returns a JSON array string like '[2]' or '[4, 1]' for multi-input models.
  Returns 'N/A' if example_inputs is None or not available.
  """
  if example_inputs is None:
    return 'N/A'
  try:
    args, kwargs = example_inputs
  except (ValueError, TypeError):
    return 'N/A'

  batch_sizes = []
  for arg in args:
    if isinstance(arg, torch.Tensor) and arg.ndim > 0:
      batch_sizes.append(arg.shape[0])
  return json.dumps(batch_sizes) if batch_sizes else 'N/A'


def compute_model_totals(
    graph_nodes: List[Any],
    ep: torch.export.ExportedProgram,
    gm: torch.fx.GraphModule
) -> Dict[str, str]:
  """Aggregate per-node stats into model-level totals."""
  total_flops = 0
  total_params = 0
  total_read = 0
  total_write = 0

  for node in graph_nodes:
    for attr in node.attrs:
      try:
        key = _attr_key(attr)
        if key == 'flops':
          total_flops += int(_attr_value(attr))
        elif key == 'params':
          total_params += int(_attr_value(attr))
        elif key == 'read_bytes':
          total_read += int(_attr_value(attr))
        elif key == 'write_bytes':
          total_write += int(_attr_value(attr))
      except (ValueError, TypeError, AttributeError):
        pass

  return {
      'total_flops': str(total_flops),
      'total_params': str(total_params),
      'total_read_bytes': str(total_read),
      'total_write_bytes': str(total_write),
      'device_info': 'N/A',
      'dtype_info': _get_model_dtype(gm),
      'batch_size': _extract_batch_sizes(ep.example_inputs),
      'timestamp': datetime.datetime.now().isoformat(),
  }
