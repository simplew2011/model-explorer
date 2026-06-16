# Node Statistics Porting Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for markdown tracking.

**Goal:** Port operator statistics (flops, params, read/write bytes, dtype, bound_type) from trace project's StatisticsCollector into model-explorer's PyTorch ExportedProgram adapter as per-node `KeyValue` attrs + model-level `groupNodeAttributes[""]`.

**Architecture:** New `node_stats_utils.py` module with adapted FLOPs/bytes/bound helpers from trace project's `flops_ops.py` and `profiling.py`, modified to work with ExportedProgram fake tensor metadata (shapes/dtypes instead of real tensors). Called from `add_node_attrs()` per node; model totals computed in `create_graph()`.

**Tech Stack:** Python 3.9+, torch.fx

---

### Task 1: Create node_stats_utils.py with adapted statistics helpers

**Files:**
- Create: `src/server/package/src/model_explorer/node_stats_utils.py`

- [ ] **Step 1: Write the file with all helper functions**

```python
"""Node statistics utilities for PyTorch ExportedProgram adapter.

Adapted from trace project's flops_ops.py and profiling.py to work with
ExportedProgram fake tensor metadata (shapes/dtypes) instead of real tensors.
"""

import datetime
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch.fx.node import Node as FxNode

# Default H100 hardware peak values for roofline model
DEFAULT_PEAK_FLOPS = 989e12  # 989 TFLOPS fp16
DEFAULT_PEAK_BANDWIDTH = 3350e9  # 3350 GB/s HBM bandwidth


def _shape_numel(shape: torch.Size | Tuple[int, ...]) -> int:
    n = 1
    for d in shape:
        n *= d
    return n


def _shape_element_size(dtype: torch.dtype) -> int:
    try:
        return torch.empty((), dtype=dtype).element_size()
    except Exception:
        return 4


# ---- Core FLOPs helper functions (direct port from flops_ops.py) ----


def flops_zero() -> int:
    return 0


def flops_elemwise(result_shape: torch.Size) -> int:
    return _shape_numel(result_shape)


def flops_matmul(
    t1_shape: torch.Size, t2_shape: torch.Size, out_shape: torch.Size
) -> int:
    def _reduce_dim(_s: torch.Size, is_first: bool) -> int:
        return _s[0] if len(_s) == 1 else _s[-1 if is_first else -2]
    reduce_dim = _reduce_dim(t1_shape, True)
    return (2 * reduce_dim - 1) * _shape_numel(out_shape)


def flops_functional_convnd(
    bias: Optional[Any], groups: int, kernel_size: torch.Size,
    in_channels: int, out_shape: torch.Size
) -> int:
    return (2 * _shape_numel(kernel_size) * in_channels
            - int(bias is None) * groups) * _shape_numel(out_shape)


# ---- Shape-based FLOPs functions (adapted from FunctionFLOPs_*) ----


def _flops_zero(out_shape, in_shapes, kwargs):
    return flops_zero()


def _flops_elemwise(out_shape, in_shapes, kwargs):
    return flops_elemwise(out_shape)


def _flops_matmul(out_shape, in_shapes, kwargs):
    return flops_matmul(in_shapes[0], in_shapes[1], out_shape)


def _flops_linear(out_shape, in_shapes, kwargs):
    # in_shapes[0]=input, in_shapes[1]=weight, in_shapes[2]=bias (optional)
    input_s = in_shapes[0]
    weight_s = in_shapes[1]
    # transpose last two dims of weight
    wt_shape = list(weight_s)
    wt_shape[-1], wt_shape[-2] = wt_shape[-2], wt_shape[-1]
    total = flops_matmul(input_s, torch.Size(wt_shape), out_shape)
    if len(in_shapes) >= 3 or kwargs.get('bias') is not None:
        total += flops_elemwise(out_shape)
    return total


def _flops_convnd(out_shape, in_shapes, kwargs):
    w_shape = in_shapes[1]
    kernel_size = w_shape[2:]
    in_channels = w_shape[1]
    bias = kwargs.get('bias')
    groups = kwargs.get('groups', 1)
    return flops_functional_convnd(bias, groups, kernel_size, in_channels, out_shape)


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


def _flops_swish(out_shape, in_shapes, kwargs):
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
    'mul': _flops_elemwise, '__mul__': _flops_elemwise,
    'truediv': _flops_elemwise,
    'sub': _flops_elemwise,
    'matmul': _flops_matmul, '__matmul__': _flops_matmul,
    'add': _flops_elemwise, '__add__': _flops_elemwise,
    'concat': _flops_zero,
    '_assert': _flops_zero,
    'eq': _flops_elemwise,
    'cat': _flops_zero,
    'linear': _flops_linear,
    'conv1d': _flops_convnd, 'conv2d': _flops_convnd, 'conv3d': _flops_convnd,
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
    'swish': _flops_swish,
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
    operator.mul -> 'mul'
    """
    if hasattr(target, '__name__'):
        return target.__name__
    name = str(target)
    if name.startswith('torch.ops.aten.'):
        parts = name[len('torch.ops.aten.'):].split('.')
        return parts[0] if parts else name
    if name.startswith('torch.ops.'):
        parts = name.split('.')
        if len(parts) >= 3:
            return parts[2]
    if name.startswith('operator.'):
        return name[len('operator.'):]
    if name.startswith('aten::'):
        return name[len('aten::'):]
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


def collect_params(fx_node: FxNode, gm: torch.fx.GraphModule) -> str:
    """Count trainable parameters used by this node via get_attr inputs."""
    param_names = set()
    for input_node in fx_node.all_input_nodes:
        if input_node.op == 'get_attr':
            param_names.add(input_node.target)
    if not param_names:
        return '0'

    count = 0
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


def collect_bound_type(
    read_bytes: str, write_bytes: str, flops: str, dtype: str
) -> str:
    """Roofline model classification using default H100 peak values."""
    try:
        r, w, f = int(read_bytes), int(write_bytes), int(flops)
    except (ValueError, TypeError):
        return 'unknown'

    machine_balance = DEFAULT_PEAK_FLOPS / DEFAULT_PEAK_BANDWIDTH
    total_bytes = r + w

    if total_bytes <= 0:
        return 'compute_bound' if f > 0 else 'unknown'

    ops_per_byte = f / total_bytes
    if ops_per_byte > machine_balance:
        return 'compute_bound'
    return 'memory_bound'


def get_model_dtype_info(gm: torch.fx.GraphModule) -> str:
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


def compute_model_totals(graph_nodes: List[Any]) -> Dict[str, str]:
    """Aggregate per-node stats into model-level totals."""
    total_flops = 0
    total_params = 0
    total_read = 0
    total_write = 0

    for node in graph_nodes:
        for attr in node.attrs:
            try:
                if attr.key == 'flops':
                    total_flops += int(attr.value)
                elif attr.key == 'params':
                    total_params += int(attr.value)
                elif attr.key == 'read_bytes':
                    total_read += int(attr.value)
                elif attr.key == 'write_bytes':
                    total_write += int(attr.value)
            except (ValueError, TypeError):
                pass

    return {
        'total_flops': str(total_flops),
        'total_params': str(total_params),
        'total_read_bytes': str(total_read),
        'total_write_bytes': str(total_write),
        'device_info': 'N/A',
        'dtype_info': 'N/A',
        'batch_size': 'N/A',
        'timestamp': datetime.datetime.now().isoformat(),
    }
```

- [ ] **Step 2: Verify the file parses correctly**

Run: `python -c "import ast; ast.parse(open('src/server/package/src/model_explorer/node_stats_utils.py').read()); print('OK')"` (from repo root)
Expected: `OK`

- [ ] **Step 3: Commit**

```bash
git add src/server/package/src/model_explorer/node_stats_utils.py
git commit -m "feat: add node_stats_utils with adapted FLOPs/params/bytes helpers"
```

---

### Task 2: Modify pytorch_exported_program_adater_impl.py to integrate stats

**Files:**
- Modify: `src/server/package/src/model_explorer/pytorch_exported_program_adater_impl.py:16-25,170-193,242-249`

- [ ] **Step 1: Add import for node_stats_utils**

Add to the existing imports block (after line 24):

```python
from . import node_stats_utils
```

- [ ] **Step 2: Append statistics to node attrs in add_node_attrs**

Add at the end of `add_node_attrs` method (after line 193, before the method ends):

```python
    if self.is_arg_node(fx_node):
      return

    if fx_node.op == 'output':
      return

    if fx_node.op == 'get_attr':
      return

    node.attrs.append(KeyValue(
        key='flops',
        value=node_stats_utils.collect_flops(fx_node)))
    node.attrs.append(KeyValue(
        key='params',
        value=node_stats_utils.collect_params(fx_node, self.gm)))
    node.attrs.append(KeyValue(
        key='read_bytes',
        value=node_stats_utils.collect_read_bytes(fx_node)))
    node.attrs.append(KeyValue(
        key='write_bytes',
        value=node_stats_utils.collect_write_bytes(fx_node)))
    node.attrs.append(KeyValue(
        key='dtype',
        value=node_stats_utils.collect_dtype(fx_node)))

    # Bound type depends on flops + io bytes
    flops_val = node.attrs[-5].value
    read_val = node.attrs[-3].value
    write_val = node.attrs[-2].value
    dtype_val = node.attrs[-1].value
    node.attrs.append(KeyValue(
        key='bound_type',
        value=node_stats_utils.collect_bound_type(
            read_val, write_val, flops_val, dtype_val)))

    # Runtime-only placeholders
    node.attrs.append(KeyValue(key='exec_cuda_time_ms', value='N/A'))
    node.attrs.append(KeyValue(key='exec_cuda_mem_b', value='N/A'))
```

- [ ] **Step 3: Add model-level aggregates in create_graph**

Replace the `create_graph` method (lines 242-246):

```python
  def create_graph(self):
    graph = Graph(id='graph', nodes=[])
    for node in self.gm.graph.nodes:
      graph.nodes.append(self.create_node(node))

    dtype_info = node_stats_utils.get_model_dtype_info(self.gm)
    model_totals = node_stats_utils.compute_model_totals(graph.nodes)
    model_totals['dtype_info'] = dtype_info

    graph.groupNodeAttributes = {'': model_totals}
    return graph
```

- [ ] **Step 4: Verify the file parses correctly**

Run: `python -c "import ast; ast.parse(open('src/server/package/src/model_explorer/pytorch_exported_program_adater_impl.py').read()); print('OK')"` (from repo root)
Expected: `OK`

- [ ] **Step 5: Commit**

```bash
git add src/server/package/src/model_explorer/pytorch_exported_program_adater_impl.py
git commit -m "feat: integrate node statistics into PyTorch adapter"
```

---

### Task 3: Write integration test and verify

**Files:**
- Create: `src/server/package/tests/test_node_stats_utils.py`

- [ ] **Step 1: Write the test**

```python
"""Tests for node_stats_utils and adapter integration."""
import pytest
import torch

# Check if torch is available (may not be in all environments)
torch_available = True
try:
    import torch
except ImportError:
    torch_available = False


@pytest.mark.skipif(not torch_available, reason='torch not installed')
class TestNodeStatsUtils:
    """Tests for node_stats_utils module functions."""

    def test_get_op_name_aten(self):
        from model_explorer.node_stats_utils import get_op_name
        assert get_op_name('torch.ops.aten.linear.default') == 'linear'
        assert get_op_name('torch.ops.aten.add.Tensor') == 'add'
        assert get_op_name('torch.ops.aten.matmul.default') == 'matmul'

    def test_get_op_name_operator(self):
        from model_explorer.node_stats_utils import get_op_name
        assert get_op_name('operator.mul') == 'mul'

    def test_get_op_name_builtin(self):
        from model_explorer.node_stats_utils import get_op_name
        import operator
        assert get_op_name(operator.add) == 'add'

    def test_shape_numel(self):
        from model_explorer.node_stats_utils import _shape_numel
        assert _shape_numel((2, 3, 4)) == 24

    def test_flops_zero(self):
        from model_explorer.node_stats_utils import flops_zero
        assert flops_zero() == 0

    def test_flops_elemwise(self):
        from model_explorer.node_stats_utils import flops_elemwise
        import torch
        assert flops_elemwise(torch.Size([2, 3])) == 6
        assert flops_elemwise(torch.Size([4, 5, 6])) == 120

    def test_flops_matmul(self):
        from model_explorer.node_stats_utils import flops_matmul
        import torch
        # matmul([2,3], [3,4]) -> [2,4], reduce_dim=3
        # flops = (2*3-1) * 8 = 5 * 8 = 40
        result = flops_matmul(
            torch.Size([2, 3]), torch.Size([3, 4]), torch.Size([2, 4])
        )
        assert result == 40

    def test_collect_bound_type_compute(self):
        from model_explorer.node_stats_utils import collect_bound_type
        # High arithmetic intensity -> compute_bound
        assert collect_bound_type('1000', '1', '1000000', 'float32') == 'compute_bound'

    def test_collect_bound_type_memory(self):
        from model_explorer.node_stats_utils import collect_bound_type
        # Low arithmetic intensity -> memory_bound
        assert collect_bound_type('1000000', '0', '100', 'float32') == 'memory_bound'

    def test_collect_bound_type_unknown(self):
        from model_explorer.node_stats_utils import collect_bound_type
        assert collect_bound_type('0', '0', '0', 'N/A') == 'unknown'


@pytest.mark.skipif(not torch_available, reason='torch not installed')
class TestAdapterStatsIntegration:
    """Integration tests: export a simple model and check node attributes."""

    def test_simple_model_has_stats(self):
        import torch
        import torch.nn as nn
        from model_explorer.pytorch_exported_program_adater_impl import (
            PytorchExportedProgramAdapterImpl,
        )

        class SimpleModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(10, 5)

            def forward(self, x):
                return torch.relu(self.linear(x))

        model = SimpleModel()
        model.eval()
        x = torch.randn(2, 10)
        ep = torch.export.export(model, (x,))
        settings = {'const_element_count_limit': 16}

        adapter = PytorchExportedProgramAdapterImpl(ep, settings)
        result = adapter.convert()

        graph = result['graphs'][0]
        assert graph.groupNodeAttributes is not None
        model_stats = graph.groupNodeAttributes.get('', {})
        assert 'total_flops' in model_stats
        assert 'total_params' in model_stats
        assert 'total_read_bytes' in model_stats
        assert 'total_write_bytes' in model_stats

        # Check at least one call_function node has stats
        stats_attrs = {'flops', 'params', 'read_bytes', 'write_bytes',
                       'dtype', 'bound_type', 'exec_cuda_time_ms',
                       'exec_cuda_mem_b'}
        call_nodes = [n for n in graph.nodes
                      if n.label not in ('getitem',) and n.namespace != 'inputs']
        found = False
        for node in call_nodes:
            attr_keys = {a.key for a in node.attrs}
            if stats_attrs.issubset(attr_keys):
                found = True
                break
        assert found, f'No node has all stats attrs {stats_attrs}'

    def test_conv2d_has_nonzero_flops(self):
        import torch
        import torch.nn as nn
        from model_explorer.pytorch_exported_program_adater_impl import (
            PytorchExportedProgramAdapterImpl,
        )

        class ConvModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = nn.Conv2d(3, 16, 3)

            def forward(self, x):
                return self.conv(x)

        model = ConvModel()
        model.eval()
        x = torch.randn(1, 3, 32, 32)
        ep = torch.export.export(model, (x,))
        settings = {'const_element_count_limit': 16}

        adapter = PytorchExportedProgramAdapterImpl(ep, settings)
        result = adapter.convert()
        graph = result['graphs'][0]

        # Find the conv2d node and check its flops > 0
        for node in graph.nodes:
            if 'conv2d' in node.label.lower():
                flops_attr = next(
                    (a for a in node.attrs if a.key == 'flops'), None
                )
                assert flops_attr is not None
                assert int(flops_attr.value) > 0, \
                    f'Expected flops > 0 for conv2d, got {flops_attr.value}'
                return

        pytest.fail('No conv2d node found in graph')
```

- [ ] **Step 2: Run the tests**

Run: `cd src/server/package && python -m pytest tests/test_node_stats_utils.py -v`
Expected: All tests pass

- [ ] **Step 3: Commit**

```bash
git add src/server/package/tests/test_node_stats_utils.py
git commit -m "test: add node statistics unit and integration tests"
```

---

### Task 4: Run code style check

- [ ] **Step 1: Run pyink formatter**

Run: `bash format.sh` (from repo root)
Expected: No formatting errors

- [ ] **Step 2: Verify all tests still pass**

Run: `cd src/server/package && python -m pytest tests/test_node_stats_utils.py -v`
Expected: All tests pass

- [ ] **Step 3: Final commit if any formatting changes**

```bash
git add -u
git commit -m "style: apply pyink formatting to node stats changes"
```
