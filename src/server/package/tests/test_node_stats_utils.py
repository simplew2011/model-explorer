"""Tests for node_stats_utils and adapter integration."""

import pytest
import torch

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

    assert get_op_name('aten.conv2d.default') == 'conv2d'
    assert get_op_name('aten.linear.default') == 'linear'
    assert get_op_name('aten.relu.default') == 'relu'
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

  def test_flops_zero_core(self):
    from model_explorer.node_stats_utils import _flops_zero_core

    assert _flops_zero_core() == 0

  def test_flops_elemwise_core(self):
    from model_explorer.node_stats_utils import _flops_elemwise_core
    import torch

    assert _flops_elemwise_core(torch.Size([2, 3])) == 6
    assert _flops_elemwise_core(torch.Size([4, 5, 6])) == 120

  def test_flops_matmul_core(self):
    from model_explorer.node_stats_utils import _flops_matmul_core
    import torch

    result = _flops_matmul_core(
        torch.Size([2, 3]), torch.Size([3, 4]), torch.Size([2, 4])
    )
    assert result == 40

  def test_collect_bound_type_compute(self):
    from model_explorer.node_stats_utils import collect_bound_type

    assert (
        collect_bound_type('1000', '1', '1000000', 'float32') == 'compute_bound'
    )

  def test_collect_bound_type_memory(self):
    from model_explorer.node_stats_utils import collect_bound_type

    assert (
        collect_bound_type('1000000', '0', '100', 'float32') == 'memory_bound'
    )

  def test_collect_bound_type_unknown(self):
    from model_explorer.node_stats_utils import collect_bound_type

    assert collect_bound_type('0', '0', '0', 'N/A') == 'unknown'


@pytest.mark.skipif(not torch_available, reason='torch not installed')
class TestAdapterStatsIntegration:
  """Integration tests: export a simple model and check node attributes."""

  def _get_attr_value(self, attrs, key):
    for a in attrs:
      if hasattr(a, 'key') and a.key == key:
        return a.value
      if isinstance(a, dict) and a.get('key') == key:
        return a.get('value')
    return None

  def test_simple_model_has_stats(self):
    import torch
    import torch.nn as nn
    from model_explorer.pytorch_enhance_adapter_impl import (
        PytorchEnhanceAdapterImpl,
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

    adapter = PytorchEnhanceAdapterImpl(ep, settings)
    result = adapter.convert()

    graph = result['graphs'][0]
    assert graph.groupNodeAttributes is not None
    model_stats = graph.groupNodeAttributes.get('overall', {})
    assert 'total_flops' in model_stats
    assert 'total_params' in model_stats
    assert 'total_read_bytes' in model_stats
    assert 'total_write_bytes' in model_stats

    stats_attrs = {
        'flops',
        'params',
        'read_bytes',
        'write_bytes',
        'dtype',
        'bound_type',
        'exec_cuda_time_ms',
        'exec_cuda_mem_b',
    }
    call_nodes = [
        n
        for n in graph.nodes
        if n.label not in ('getitem',) and n.namespace != 'inputs'
    ]
    found = False
    for node in call_nodes:
      attr_keys = set()
      for a in node.attrs:
        if hasattr(a, 'key'):
          attr_keys.add(a.key)
        elif isinstance(a, dict):
          attr_keys.add(a.get('key', ''))
      if stats_attrs.issubset(attr_keys):
        found = True
        break
    assert found, f'No node has all stats attrs {stats_attrs}'

  def test_conv2d_has_nonzero_flops(self):
    import torch
    import torch.nn as nn
    from model_explorer.pytorch_enhance_adapter_impl import (
        PytorchEnhanceAdapterImpl,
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

    adapter = PytorchEnhanceAdapterImpl(ep, settings)
    result = adapter.convert()
    graph = result['graphs'][0]

    for node in graph.nodes:
      conv_related = (
          'conv' in node.label.lower() or 'conv' in node.namespace.lower()
      )
      if conv_related and node.namespace != 'inputs':
        flops_val = self._get_attr_value(node.attrs, 'flops')
        if flops_val is not None:
          assert int(flops_val) > 0, f'Expected flops > 0, got {flops_val}'
          return

    pytest.fail('No conv node with flops > 0 found in graph')
