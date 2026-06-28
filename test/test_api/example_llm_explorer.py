import os
import json
import datetime
from typing import Any
from dataclasses import asdict

import warnings
warnings.filterwarnings('ignore', category=FutureWarning)

import torch


def setup_model(
        model_name_or_path: str,
        batch_size: int=1,
        layers: int=-1,
        seq_len: int=128,
        dtype: str ='float16',
        use_eager_attention: bool=True,
        prompt: list[str] = ['Vastai Technologies.'],
        device: str='cpu',
        **kwargs):
    
    from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM, logging
    logging.set_verbosity_error()
    import model_explorer
    
    # model define from config
    trust_remote_code = kwargs.get('trust_remote_code', False)
    config = AutoConfig.from_pretrained(
        model_name_or_path,
        trust_remote_code=trust_remote_code)
    if layers > config.num_hidden_layers:
        raise ValueError(f"layers {layers} cannot be greater than the original model layers {config.num_hidden_layers}")
    elif layers > 0:
        config.num_hidden_layers_src = config.num_hidden_layers
        config.num_hidden_layers = layers
        if getattr(config, 'vision_config', False):
            config.vision_config.depth = layers
        if getattr(config, 'layer_types', False):
            # special for 'Qwen3-Next-80B-A3B-Instruct' config
            config.layer_types = config.layer_types[:layers]

    if use_eager_attention:
        config._attn_implementation = 'eager'

    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
    tokenizer.pad_token = tokenizer.eos_token # special for 'Meta-Llama-3.1-8B-Instruct'
    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        device_map=device,
        dtype=getattr(torch, dtype),
        trust_remote_code=trust_remote_code,
        config=config
        ).eval()
    model.config.use_cache = False

    # input sample define
    inputs = tokenizer(
        prompt*batch_size,
        padding="max_length",
        max_length=seq_len,
        truncation=True,
        return_tensors="pt",
    ).to(model.device)
    # input_ids = inputs.input_ids
    inputs.data.pop('attention_mask', None)
    inputs = inputs.get('input_ids').to(model.device)

    return model, inputs


def model_explorer_convert(
        model: torch.nn.Module,
        args: tuple[Any, ...],
        export_path: str,
        **kwargs):
    # from model_explorer.pytorch_exported_program_adater_impl import PytorchExportedProgramAdapterImpl
    from model_explorer.pytorch_enhance_adapter_impl import PytorchEnhanceAdapterImpl

    # export model to exported_program
    exported_program_model = torch.export.export(model, (args, ), strict=False)
    
    # torch 2.10, if don't want to decompose anything, set decomp_table={}
    # torch 2.8 is unnecessary
    exported_program_model = exported_program_model.run_decompositions(decomp_table={})

    # get an adapter
    settings = {
      'const_element_count_limit': 16,
      'hide_non_user_inputs': True,
      }
    adapter = PytorchEnhanceAdapterImpl(exported_program_model, settings)

    # do adapter convert to json graph
    graphs = adapter.convert()
    graphs_data = {'graphs': [asdict(g) for g in graphs.get('graphs', [])]}

    with open(export_path, 'w', encoding="utf-8") as f:
        json.dump(graphs_data, f, ensure_ascii=False, indent=2)

    return export_path


def flops_to_string(flops: int) -> str:
    """Convert raw FLOPs to human-readable string."""
    if flops >= 1e18:
        return f"{flops / 1e18:.2f} EFLOPs"
    elif flops >= 1e15:
        return f"{flops / 1e15:.2f} PFLOPs"
    elif flops >= 1e12:
        return f"{flops / 1e12:.2f} TFLOPs"
    elif flops >= 1e9:
        return f"{flops / 1e9:.2f} GFLOPs"
    elif flops >= 1e6:
        return f"{flops / 1e6:.2f} MFLOPs"
    elif flops >= 1e3:
        return f"{flops / 1e3:.2f} KFLOPs"
    else:
        return str(flops)


def params_to_string(params: int) -> str:
    """Convert raw parameter count to human-readable string."""
    if params >= 1e9:
        return f"{params / 1e9:.2f} B"
    elif params >= 1e6:
        return f"{params / 1e6:.2f} M"
    elif params >= 1e3:
        return f"{params / 1e3:.2f} K"
    else:
        return str(params)


def number_to_string(num: int) -> str:
    """Convert raw number to human-readable string (bytes)."""
    if num >= 1e9:
        return f"{num / 1e9:.2f} G"
    elif num >= 1e6:
        return f"{num / 1e6:.2f} M"
    elif num >= 1e3:
        return f"{num / 1e3:.2f} K"
    else:
        return str(num)


def get_model_params(model: torch.nn.Module):
    """Get model parameter statistics (same as trace/utils/exporter.py)."""
    import re
    total = sum(p.numel() for p in model.parameters())
    by_name = {}
    leaf_class_first = {}
    module_classes = {}
    for name, m in model.named_modules():
        module_classes[name] = m.__class__.__name__
        cnt = sum(p.numel() for p in m.parameters())
        if name:
            by_name[name] = cnt
            leaf = name.split(".")[-1]
            key = (leaf, m.__class__.__name__)
            if key not in leaf_class_first:
                leaf_class_first[key] = cnt
    return {
        "total": total,
        "by_name": by_name,
        "leaf_class_first": leaf_class_first,
        "module_classes": module_classes,
    }


def get_model_params_content(model: torch.nn.Module):
    """Get model parameter annotation (same logic as trace/utils/exporter.py)."""
    import re

    model_param_dict = get_model_params(model)
    _total = model_param_dict["total"]
    _leaf = model_param_dict["leaf_class_first"]
    _module_classes = model_param_dict.get("module_classes", {})
    _model_str = str(model)
    annotated_str_lines = []
    annotated_lines = []

    for _line in _model_str.splitlines():
        _ann = _line
        _val = 0
        _pct = 0
        _ann_str = _ann
        # Match "(0-1): 2 x LayerNorm(" format (repeated modules)
        m3 = re.search(r"^\s*\((\d+-\d+)\):\s*(\d+)\s*x\s*([A-Za-z0-9_]+)\(", _line)
        # Match "(name): ClassName(" format
        m2 = re.search(r"^\s*\(([^)]+)\):\s*([A-Za-z0-9_]+)\(", _line)
        # Match root model class
        m1 = re.match(r"^\s*([A-Za-z0-9_]+)\(", _line)

        if m3:
            _cls = m3.group(3)
            names = [n for n, c in _module_classes.items() if c == _cls]
            if names:
                total_cls = sum(
                    model_param_dict["by_name"].get(n, 0) for n in names
                )
                per_val = int(round(total_cls / len(names))) if names else 0
                _val = per_val
                _pct = round(_val * 100.0 / _total, 3) if _total > 0 else 0.0
                _ann_str = _ann.rstrip() + f"  # {_val} = {params_to_string(_val)} = {_pct}% Params"
        elif m2:
            _name, _cls = m2.group(1), m2.group(2)
            _key = (_name, _cls)
            if _key in _leaf:
                _val = int(_leaf[_key])
                _pct = round(_val * 100.0 / _total, 3) if _total > 0 else 0.0
                _ann_str = _ann.rstrip() + f"  # {_val} = {params_to_string(_val)} = {_pct}% Params"
        elif m1 and m1.group(1) == model.__class__.__name__:
            _val = int(_total)
            _pct = 100.000
            _ann_str = _ann.rstrip() + f"  # {_val} = {params_to_string(_val)} = {_pct}% Params"

        annotated_str_lines.append(_ann_str)
        annotated_lines.append([_ann, _val, _pct])

    return "\n".join(annotated_str_lines), _total


def export_ops_info(
        graphs_data: dict,
        model: torch.nn.Module,
        export_path: str,
        **kwargs):
    """Export operator statistics to markdown file.

    Args:
        graphs_data: The graphs dict from PytorchEnhanceAdapterImpl.convert()
        model: The original PyTorch model (for params info)
        export_path: Output path for the markdown file (e.g., 'model.md')
    """
    import re

    graph = graphs_data['graphs'][0]
    overall = graph.get('groupNodeAttributes', {}).get('overall', {})
    nodes = graph.get('nodes', [])
    node_labels_to_hide = set(graph.get('nodeLabelsToHide', []))

    # Hardware info (simplified for CPU)
    hardware_head = ["Metric", "Value"]
    hardware_rows = [
        ["device_count", 1],
        ["name", "cpu"],
        ["hbm_bw_gb_per_sec", "N/A"],
        ["peak_fp32_tflops", "N/A"],
        ["peak_bf16_tflops", "N/A"],
        ["peak_fp16_tflops", "N/A"],
    ]

    # Overall info
    model_config = getattr(model, 'config', None)
    total_flops = int(overall.get('total_flops', '0'))
    # Use actual model parameters (not from graphs_data which may double-count tied weights)
    total_params = sum(p.numel() for p in model.parameters())
    total_read = int(overall.get('total_read_bytes', '0'))
    total_write = int(overall.get('total_write_bytes', '0'))

    overall_head = ["Metric", "Value"]
    overall_rows = [
        ["model_name", getattr(model_config, 'name_or_path', 'N/A') if model_config else 'N/A'],
        ["model_type", getattr(model_config, 'model_type', 'N/A') if model_config else 'N/A'],
        ["model_dtype", overall.get('dtype_info', 'N/A')],
        ["batch_size", overall.get('batch_size', 'N/A')],
        ["num_hidden_layers", getattr(model_config, 'num_hidden_layers', 'N/A') if model_config else 'N/A'],
        ["total_flops", flops_to_string(total_flops)],
        ["total_parameters", params_to_string(total_params)],
        ["total_read", number_to_string(total_read)],
        ["total_write", number_to_string(total_write)],
        ["timestamp", overall.get('timestamp', 'N/A')],
        ["powered_by", '[Model Explorer](https://github.com/google-ai-edge/model-explorer)'],
    ]

    # Node statistics
    op_detail_headers = [
        "Node_Name", "Node_Type", "Node_Subgraph",
        "Input_Shapes", "Output_Shapes",
        "FLOPs", "Parameters", "Read_Bytes(B)", "Write_Bytes(B)",
        "Bound_Type", "DType", "Exec_Cuda_Time(MS)", "Exec_Cuda_Mem(B)", "Attributes",
    ]

    def get_attr_value(attrs, key):
        for attr in attrs:
            if attr.get('key') == key:
                return attr.get('value', '')
        return ''

    def get_node_attrs(attrs):
        """Format node attributes as a compact string."""
        # Get the original args/kwargs from the node
        # The attrs list contains key-value pairs
        args_list = []
        kwargs_dict = {}
        for attr in attrs:
            key = attr.get('key', '')
            value = attr.get('value', '')
            if key.startswith('__'):
                continue  # Skip internal attrs
            if key in ('flops', 'params', 'read_bytes', 'write_bytes',
                       'bound_type', 'dtype', 'input_shapes', 'output_shapes',
                       'exec_cuda_time_ms', 'exec_cuda_mem_b'):
                continue  # Skip already displayed attrs
            if value:
                args_list.append(f"{key}={value}")
        return f"({', '.join(args_list)}, {{}})" if args_list else "({}, {})"

    node_data = []
    for node in nodes:
        # Skip nodes that are in nodeLabelsToHide (weights, constants, etc.)
        if node.get('label', '') in node_labels_to_hide:
            continue
        attrs = node.get('attrs', [])
        # Skip placeholder/output nodes (no flops attribute = not a real operator)
        has_flops = any(a.get('key') == 'flops' for a in attrs)
        if not has_flops:
            continue
        node_data.append([
            node.get('id', 'N/A'),
            'Operation',
            node.get('namespace', ''),
            get_attr_value(attrs, 'input_shapes'),
            get_attr_value(attrs, 'output_shapes'),
            get_attr_value(attrs, 'flops'),
            get_attr_value(attrs, 'params'),
            get_attr_value(attrs, 'read_bytes'),
            get_attr_value(attrs, 'write_bytes'),
            get_attr_value(attrs, 'bound_type'),
            get_attr_value(attrs, 'dtype'),
            get_attr_value(attrs, 'exec_cuda_time_ms') or '0.0',
            get_attr_value(attrs, 'exec_cuda_mem_b') or '0',
            get_node_attrs(attrs),
        ])

    # Module graph
    params_str, _ = get_model_params_content(model)

    # Generate markdown
    md_content = "# Model Operator Statistics Information\n\n"

    # Hardware section
    md_content += "## hardware\n\n"
    md_content += f"| {hardware_head[0]} | {hardware_head[1]} |\n"
    md_content += "| --- | --- |\n"
    for row in hardware_rows:
        md_content += f"| {row[0]} | {row[1]} |\n"

    # Overall section
    md_content += "\n\n---\n\n"
    md_content += "## overall\n\n"
    md_content += f"| {overall_head[0]} | {overall_head[1]} |\n"
    md_content += "| --- | --- |\n"
    for row in overall_rows:
        md_content += f"| {row[0]} | {row[1]} |\n"

    # Node statistics section
    md_content += "\n\n---\n\n"
    md_content += "## node_statistics\n\n"
    md_content += "| " + " | ".join(op_detail_headers) + " |\n"
    md_content += "|" + "---|" * len(op_detail_headers) + "\n"

    for row_data in node_data:
        escaped_row = [str(cell).replace("|", "\\|") for cell in row_data]
        md_content += "| " + " | ".join(escaped_row) + " |\n"

    # Module graph section
    md_content += "\n\n---\n\n"
    md_content += "## module_graph\n\n"
    md_content += "```python\n" + params_str + "\n```\n"

    # Write to file
    with open(export_path, 'w', encoding='utf-8') as f:
        f.write(md_content)

    print(f"Exported operator stats to: {export_path}")
    return export_path


if __name__ == "__main__":

    args = {
        'model_name_or_path': '/cx8k/fs101/wzp/code/0929/vama/models/Qwen/Qwen3-0.6B',
        'layers': 1,
        'use_eager_attention': True,
        'trust_remote_code': False,
        'dtype': 'float16',
        'device': 'cpu',
        'seq_len': 128,
        'batch_size': 1,
        'prompt': ['Vastai Technologies.'],
        'input_shape': [3, 224, 224],
        'export_path': 'vama_model_graph1.json',
        'unknown_args': {}}
    
    # setup model and input data
    model, inputs = setup_model(**args)

    save_dir = os.path.dirname(os.path.abspath(args['export_path']))
    os.makedirs(save_dir, exist_ok=True)

    # Export graph JSON
    model_explorer_convert(
        model=model,
        args=inputs,
        export_path=args['export_path'])

    # Export operator stats markdown
    md_path = os.path.splitext(args['export_path'])[0] + '_stats.md'
    with open(args['export_path'], 'r', encoding='utf-8') as f:
        graphs_data = json.load(f)
    export_ops_info(
        graphs_data=graphs_data,
        model=model,
        export_path=md_path)
        

'''
transformers==4.57.1
python test/test_api/example_llm_explorer.py
'''
