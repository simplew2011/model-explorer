# Node Statistics Porting Design

> Port operator statistics from trace project's StatisticsCollector into model-explorer's PyTorch ExportedProgram adapter as per-node attributes + model-level aggregates.

## Goal

Add per-node statistics (flops, params, read/write bytes, dtype, bound_type) to each node in the PyTorch adapter, plus model-level aggregates. Compute what's possible from static ExportedProgram graph metadata; use "N/A" for runtime-only stats (exec_cuda_time_ms, exec_cuda_mem_b). Skip already-supported attributes (in/out shapes, schema args, namespace, label).

## Architecture

Two touched files, one new file:

- **NEW: `node_stats_utils.py`** — Ported FLOPs/params/bytes/bound helpers adapted from trace project's `utils/flops_ops.py` and `utils/profiling.py`, modified to work with ExportedProgram fake tensor metadata (shapes/dtypes instead of real tensors).
- **MODIFY: `pytorch_exported_program_adater_impl.py`** — Call helpers from `add_node_attrs()` per node; compute model totals after graph building in `create_graph()`.
- (unchanged) `graph_builder.py` — Existing `KeyValue`, `GraphNode`, `Graph.groupNodeAttributes` data models used as-is.

## Data Flow

```
create_node(fx_node)
  -> add_node_attrs(fx_node, node)
       -> build existing attrs (schema args, input values)
       -> node_stats_utils.collect_flops(fx_node, gm)   -> node.attrs.append(KeyValue("flops", ...))
       -> node_stats_utils.collect_params(fx_node, gm)  -> node.attrs.append(KeyValue("params", ...))
       -> node_stats_utils.collect_read_bytes(...)       -> node.attrs.append(KeyValue("read_bytes", ...))
       -> node_stats_utils.collect_write_bytes(...)      -> node.attrs.append(KeyValue("write_bytes", ...))
       -> node_stats_utils.collect_dtype(...)            -> node.attrs.append(KeyValue("dtype", ...))
       -> node_stats_utils.collect_bound_type(...)       -> node.attrs.append(KeyValue("bound_type", ...))
       + placeholders for exec_cuda_time_ms, exec_cuda_mem_b

create_graph()
  -> after building all nodes, iterate to compute:
       total_flops = sum(node flops)
       total_params = sum(node params)
       total_read_bytes = sum(node read_bytes)
       total_write_bytes = sum(node write_bytes)
  -> graph.groupNodeAttributes = {
       "": {
         "total_flops": str(sum),
         "total_params": str(sum),
         ...
       }
     }
```

## node_stats_utils.py Functions

### Function name extraction

```python
def get_op_name(target) -> str:
    # torch.ops.aten.linear.default -> "linear"
    # operator.mul -> "mul"
    # <built-in function add> -> "add"
```

### FLOPs computation

Port `FUNCTION_FLOPs_MAPPING` and all `FunctionFLOPs_*` functions from `logs/trace/utils/flops_ops.py`. Adapt each to accept fake tensor metadata (shapes as `torch.Size` or tuple, numel as product) instead of `torch.Tensor`:

```python
FUNCTION_FLOPs_MAPPING = {
    'mul': flops_elemwise, 'add': flops_elemwise, 'sub': flops_elemwise,
    'matmul': flops_matmul, 'linear': flops_linear,
    'conv1d': flops_convnd, 'conv2d': flops_convnd, 'conv3d': flops_convnd,
    'relu': flops_relu, 'gelu': flops_gelu, 'silu': flops_silu,
    'softmax': flops_softmax, 'sigmoid': flops_sigmoid, 'tanh': flops_tanh,
    # ... ~30 total activation + op functions
    'getattr': flops_zero, 'getitem': flops_zero, 'cat': flops_zero,
}

def collect_flops(fx_node, gm) -> str:
    # extract op name from fx_node.target
    # lookup in FUNCTION_FLOPs_MAPPING
    # extract input shapes from predecessor nodes' meta['val']
    # extract output shape from fx_node.meta['val']
    # call mapped function with shapes
    # return str(flops)
```

### Parameter counting

```python
def collect_params(fx_node, gm) -> str:
    # for each input node that is a 'get_attr' op:
    #   check if the attribute is a tensor parameter (by name convention)
    #   count numel() = prod(shape)
    # return str(count)
```

### IO bytes

```python
def collect_read_bytes(fx_node, gm) -> str:
    # for each input node with meta['val']:
    #   sum(prod(shape) * dtype.itemsize)
    # return str(bytes)

def collect_write_bytes(fx_node, gm) -> str:
    # from fx_node.meta['val']:
    #   sum(prod(shape) * dtype.itemsize)
    # return str(bytes)
```

### Dtype

```python
def collect_dtype(fx_node, gm) -> str:
    # from fx_node.meta['val'] first tensor's dtype
    # return str(dtype)
```

### Bound type (roofline)

```python
def collect_bound_type(read_bytes, write_bytes, flops, dtype) -> str:
    # machine_balance = 989e12 / 3350e9  # default H100 values
    # ops_per_byte = flops / (read_bytes + write_bytes)
    # return "compute_bound" or "memory_bound" or "unknown"
```

## Per-node attrs (appended to node.attrs)

| Key | Value | Type |
|-----|-------|------|
| `flops` | Estimated FLOPs | str(int) |
| `params` | Parameter count | str(int) |
| `read_bytes` | Input bytes | str(int) |
| `write_bytes` | Output bytes | str(int) |
| `dtype` | Data type string | str |
| `bound_type` | compute_bound / memory_bound / unknown | str |
| `exec_cuda_time_ms` | "N/A" | str |
| `exec_cuda_mem_b` | "N/A" | str |

## Model-level aggregates (graph.groupNodeAttributes[""])

| Key | Value |
|-----|-------|
| `total_flops` | str(sum) |
| `total_params` | str(sum) |
| `total_read_bytes` | str(sum) |
| `total_write_bytes` | str(sum) |
| `device_info` | "N/A" |
| `dtype_info` | str(inferred dtype) |
| `batch_size` | "N/A" |
| `timestamp` | ISO datetime string |

## Skipped (already supported)

- in/out shapes → `outputsMetadata[].attrs["tensor_shape"]`
- schema args → `node.attrs[{arg_name: value}]`
- input placeholder values → `node.attrs["__value"]`
- namespace → `node.namespace`
- label → `node.label`
- subgraph → `node.namespace` (module hierarchy)
- func_name → `node.label` (operator name)

## Edge cases

- **placeholder nodes**: Skip statistics (no computation)
- **get_attr nodes**: Only count flops=0, params=numel if is parameter
- **output node**: Skip statistics
- **nodes without meta['val']**: Return "N/A" for all computed stats
- **nodes with list/tuple outputs**: Iterate each fake tensor in the list
- **nodes with non-tensor outputs (bool, None)**: Return 0 for bytes, "N/A" for dtype
