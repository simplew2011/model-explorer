#!/usr/bin/env python3
"""Model Explorer helper: export graphs JSON and visualize.

Usage:
  # Export a .pt2 model to graphs JSON
  python logs/123.py --mode export model.pt2 -o graphs.json

  # Export with original adapter (no enhanced stats)
  python logs/123.py --mode export model.pt2 -o graphs.json --adapter builtin_pytorch_exportedprogram

  # Load a graphs JSON file and open in browser
  python logs/123.py --mode view graphs.json

Requires: model_explorer, torch (pip install ai-edge-model-explorer torch)
"""

import argparse
import json
import os
import sys


def export_graphs_json(
    model_path: str,
    output_path: str,
    adapter_id: str = 'builtin_pytorch_enhance',
    const_element_count_limit: int = 16,
    hide_non_user_inputs: bool = True,
) -> str:
  """Export a .pt2 model to graphs JSON.

  Args:
    model_path: Path to the .pt2 exported program file.
    output_path: Path to save the graphs JSON.
    adapter_id: Adapter to use ('builtin_pytorch_enhance' or
      'builtin_pytorch_exportedprogram').
    const_element_count_limit: Max elements to show for constant tensors.
    hide_non_user_inputs: Hide parameter/buffer placeholder nodes.

  Returns:
    The output path.
  """
  import torch
  from model_explorer.utils import convert_adapter_response

  print(f'Loading model: {model_path}')
  ep = torch.export.load(model_path)

  settings = {
      'const_element_count_limit': const_element_count_limit,
      'hide_non_user_inputs': hide_non_user_inputs,
  }

  if adapter_id == 'builtin_pytorch_enhance':
    from model_explorer.pytorch_enhance_adapter_impl import (
        PytorchEnhanceAdapterImpl,
    )
    adapter = PytorchEnhanceAdapterImpl(ep, settings)
  else:
    from model_explorer.pytorch_exported_program_adater_impl import (
        PytorchExportedProgramAdapterImpl,
    )
    adapter = PytorchExportedProgramAdapterImpl(ep, settings)

  print(f'Converting with adapter: {adapter_id}')
  graphs = adapter.convert()
  response = convert_adapter_response(graphs)

  # add label
  if response is not None:
    response['label'] = os.path.splitext(os.path.basename(output_path))[0]

  # Write the path of the .pt2 source into the model-level attributes
  graphs_list = (response or {}).get('graphs', [])
  if graphs_list:
    graphs0 = graphs_list[0]
    gna = graphs0.get('groupNodeAttributes') or {}
    model_stats = gna.get('overall') or {}
    if isinstance(model_stats, dict):
      model_stats['source_file'] = os.path.abspath(model_path)
      gna['overall'] = model_stats
      graphs0['groupNodeAttributes'] = gna

  # Ensure output directory exists
  os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)

  with open(output_path, 'w') as f:
    json.dump(response, f, indent=2)
  print(f'Exported to {output_path}')
  return output_path


def view_graphs_json(
    json_path: str,
    host: str = '127.0.0.1',
    port: int = 8080,
):
  """Load a graphs JSON file and open in browser.

  Args:
    json_path: Path to the graphs JSON file.
    host: Server host.
    port: Server port.
  """
  from model_explorer import config as me_config
  from model_explorer.apis import visualize_from_config

  print(f'Loading graphs JSON: {json_path}')
  with open(json_path, 'r') as f:
    graphs_data = json.load(f)

  name = os.path.splitext(os.path.basename(json_path))[0]

  cfg = me_config()
  graphs_index = len(cfg.graphs_list)
  cfg.graphs_list.append(json.dumps(graphs_data))

  model_source = {'url': f'graphs://{name}/{graphs_index}'}
  cfg.model_sources.append(model_source)

  print(f'Starting visualization for "{name}"...')
  visualize_from_config(config=cfg, host=host, port=port)


def main():
  parser = argparse.ArgumentParser(
      description='Model Explorer helper: export graphs JSON and visualize'
  )
  parser.add_argument(
      '--mode',
      default='view',
      choices=['export', 'view'],
      help='Mode: export model to JSON, or view JSON in browser',
  )
  parser.add_argument(
      '--path',
      # default='./logs/test_model.pt2',
      # default='logs/output.json',
      default='vama_model_graph.json',
      help='Model path (.pt2) for export, or JSON path for view',
  )
  parser.add_argument(
      '-o', '--output', default='logs/output.json',
      help='Output JSON file path (export mode only)',
  )
  parser.add_argument(
      '--adapter',
      default='builtin_pytorch_enhance',
      choices=['builtin_pytorch_enhance', 'builtin_pytorch_exportedprogram'],
      help='Adapter to use for conversion (export mode only)',
  )
  parser.add_argument(
      '--host', default='127.0.0.1', help='Server host',
  )
  parser.add_argument(
      '--port', type=int, default=8080, help='Server port',
  )
  parser.add_argument(
      '--hide-non-user-inputs',
      action='store_true',
      default=True,
      help='Show all placeholder nodes (params/buffers) in graph',
  )

  args = parser.parse_args()

  if args.mode == 'export':
    output_path = export_graphs_json(
        model_path=args.path,
        output_path=args.output,
        adapter_id=args.adapter,
        hide_non_user_inputs=args.hide_non_user_inputs,
    )
    view_graphs_json(
        json_path=output_path, host=args.host, port=args.port,
    )

  elif args.mode == 'view':
    view_graphs_json(
        json_path=args.path, host=args.host, port=args.port,
    )


if __name__ == '__main__':
  main()
