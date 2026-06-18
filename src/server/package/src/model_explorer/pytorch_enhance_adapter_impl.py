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

import torch
import torch.fx

from . import node_stats_utils
from .graph_builder import GraphNode, KeyValue
from .pytorch_exported_program_adater_impl import (
    PytorchExportedProgramAdapterImpl,
)
from .types import ModelExplorerGraphs
from .consts import DEFAULT_SETTINGS

# Ops to hide from the graph visualization.
# OPS_TO_HIDE = [
#     'aten._assert_tensor_metadata',
# ]
OPS_TO_HIDE = []


class PytorchEnhanceAdapterImpl(PytorchExportedProgramAdapterImpl):
  """PyTorch adapter implementation with enhanced operator statistics."""

  def __init__(self, ep, settings=DEFAULT_SETTINGS):
    super().__init__(ep, settings)
    self.user_input_names = self._get_user_input_names()

  def _get_user_input_names(self):
    import torch.export.graph_signature as gs
    names = set()
    for spec in self.ep.graph_signature.input_specs:
      if spec.kind == gs.InputKind.USER_INPUT and hasattr(spec.arg, 'name'):
        names.add(spec.arg.name)
    return names

  def add_node_attrs(self, fx_node: torch.fx.node.Node, node: GraphNode):
    super().add_node_attrs(fx_node, node)

    if self.is_arg_node(fx_node):
      return

    if fx_node.op == 'output':
      return

    if fx_node.op == 'get_attr':
      return

    flops_val = node_stats_utils.collect_flops(fx_node)
    params_val = node_stats_utils.collect_params(fx_node, self.gm, self.ep)
    read_val = node_stats_utils.collect_read_bytes(fx_node)
    write_val = node_stats_utils.collect_write_bytes(fx_node)
    dtype_val = node_stats_utils.collect_dtype(fx_node)
    in_shapes_val = node_stats_utils.collect_input_shapes(fx_node)
    out_shapes_val = node_stats_utils.collect_output_shapes(fx_node)
    bound_val = node_stats_utils.collect_bound_type(
        read_val, write_val, flops_val, dtype_val
    )
    node.attrs.append(KeyValue(key='dtype', value=dtype_val))
    node.attrs.append(KeyValue(key='input_shapes', value=in_shapes_val))
    node.attrs.append(KeyValue(key='output_shapes', value=out_shapes_val))
    node.attrs.append(KeyValue(key='flops', value=flops_val))
    node.attrs.append(KeyValue(key='params', value=params_val))
    node.attrs.append(KeyValue(key='read_bytes', value=read_val))
    node.attrs.append(KeyValue(key='write_bytes', value=write_val))
    node.attrs.append(KeyValue(key='bound_type', value=bound_val))

    node.attrs.append(KeyValue(key='exec_cuda_time_ms', value='N/A'))
    node.attrs.append(KeyValue(key='exec_cuda_mem_b', value='N/A'))

  def create_graph(self):
    graph = super().create_graph()

    # Hide ops that are not useful for visualization.
    hidden_labels = list(OPS_TO_HIDE)

    # hide_non_user_inputs
    # like weight/bias in conv op or mean/var in norm op
    if self.settings.get('hide_non_user_inputs', True):
      for node in self.gm.graph.nodes:
        if node.op == 'placeholder' and node.name not in self.user_input_names:
          hidden_labels.append(str(node.target))
    if hidden_labels:
        graph.nodeLabelsToHide = hidden_labels

    model_totals = node_stats_utils.compute_model_totals(
        graph.nodes, self.ep, self.gm
    )
    graph.groupNodeAttributes = {'overall': model_totals}
    return graph

  def convert(self) -> ModelExplorerGraphs:
    return {'graphs': [self.create_graph()]}
