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
    exported_program_model = torch.export.export(model, (args, ))
    
    # torch2.10, if don't want to decompose anything, set decomp_table={}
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
        'export_path': 'vama_model_graph.json',
        'unknown_args': {}}
    
    # setup model and input data
    model, inputs = setup_model(**args)

    save_dir = os.path.dirname(os.path.abspath(args['export_path']))
    os.makedirs(save_dir, exist_ok=True)

    model_explorer_convert(
        model=model,
        args=inputs,
        export_path=args['export_path'])
        

'''
transformers==4.57.1
python test/test_api/example_llm_explorer.py
'''
