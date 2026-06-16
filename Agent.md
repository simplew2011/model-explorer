# Model Explorer - Agent Guide

## Project Overview

**Model Explorer** is an open-source tool by Google AI Edge for intuitive, hierarchical visualization of machine learning model graphs. It organizes model operations into nested layers that users can dynamically expand or collapse, with GPU-accelerated rendering and a plugin-based extension system.

- **Repository**: `google-ai-edge/model-explorer`
- **PyPI Package**: `ai-edge-model-explorer` (v0.1.32)
- **npm Package**: `ai-edge-model-explorer-visualizer`
- **C++ Adapter Package**: `ai-edge-model-explorer-adapter` (~0.1.14, pybind11, not on Windows)
- **License**: Apache 2.0
- **Python**: >= 3.9, 2-space indent, 80-char line limit
- **Frontend**: Angular 17+ (standalone components, signals-based reactive state)
- **Rendering**: Three.js (WebGL) + orthographic camera + d3.zoom
- **Layout**: Dagre (directed acyclic graph layout) in Web Worker
- **Backend**: Flask (Python threading)
- **C++ Build**: Bazel + Pigweed (code style)
- **Style Check**: `ci/code_style_check.sh` (copyright headers + PyInk/Black)

## Supported Model Formats

| Format | Adapter ID | Engine | Notes |
|--------|-----------|--------|-------|
| TFLite (FlatBuffer) | `builtin_tflite_flatbuffer_adapter` | C++ Direct | Fastest; built-in/custom ops |
| TFLite (MLIR) | `builtin_tflite_mlir_adapter` | C++ MLIR | TFLite dialect |
| TF SavedModel | `builtin_tf_direct_adapter` | C++ Direct | NodeDef protobuf parsing |
| TF MLIR | `builtin_tf_mlir_adapter` | C++ MLIR | TF1/TF2 + JAX XlaCallModule |
| GraphDef | `builtin_graphdef_adapter` | C++ Direct | `.pb`/`.pbtxt`/`.graphdef` via ReadBinaryProto |
| MLIR | `builtin_mlir_adapter` | C++ MLIR | TF/TFLite/StableHLO/TOSA dialects |
| PyTorch ExportedProgram | `builtin_pytorch_exportedprogram_adapter` | Pure Python | No C++ dep required |
| JSON / TFJS | `builtin_json` | Frontend only | In-browser JSON processing |
| XLA HLO | `hlo_adapter` | C++ Direct | Radius-based filtering, tuple folding |
| Custom | User extension | Python/C++ | Auto-registered via metaclass |

**Community adapters**: ONNX (justinchuby), VGF (Arm), TOSA (Arm)

---

## Architecture Diagram 1: Overall System

```
                                ┌────────────────────────────────────────────┐
                                │               USER INTERFACES               │
                                ├────────────────────────────────────────────┤
                                │                                            │
     ┌──────────┐    ┌──────────┴─────┐    ┌───────────────────────────────┐ │
     │   CLI    │    │  Python API    │    │   Web Component (npm)          │ │
     │model-exp │    │ model_explorer │    │ <model-explorer-visualizer>    │ │
     │lorer    │    │ .visualize()   │    │   Angular | React | Next.js   │ │
     └────┬─────┘    └──────┬─────────┘    └───────────────┬───────────────┘ │
          │                 │                               │                │
          │        ┌────────▼───────────────────────┐       │                │
          │        │     ModelExplorerConfig         │       │                │
          │        │  - model_sources[]              │       │                │
          │        │  - graphs_list[]                │       │                │
          │        │  - node_data_sources[]          │       │                │
          │        │  - reuse_server_host/port       │       │                │
          │        └────────┬───────────────────────┘       │                │
          │                 │                               │                │
          ▼                 ▼                               │                │
┌─────────────────────────────────────────────────┐          │                │
│              FLASK SERVER (server.py)            │          │                │
│  ┌─────────────────────────────────────────────┐│          │                │
│  │  API Endpoints:                             ││          │                │
│  │  GET  /api/v1/get_extensions                 ││          │                │
│  │  GET  /api/v1/send_command?json=...         ││          │                │
│  │  POST /apipost/v1/send_command               ││          │                │
│  │  POST /apipost/v1/upload                     ││          │                │
│  │  GET  /api/v1/load_graphs_json?graph_index=N ││          │                │
│  │  GET  /api/v1/load_node_data?node_data_index=││          │                │
│  │  GET  /api/v1/read_text_file?path=...        ││          │                │
│  │  GET  /api/v1/check_new_version              ││          │                │
│  │  GET  /api/v1/notify_user_provided_model_path││          │                │
│  │  POST /apipost/v1/update_config              ││          │                │
│  │  POST /apipost/v1/refresh_page               ││          │                │
│  │  GET  /apistream/server_director (SSE)       ││          │                │
│  │  GET  /check_health                          ││          │                │
│  │  GET  /                → web_app/index.html  ││          │                │
│  │  GET  /<path>          → static files        ││          │                │
│  └─────────────────────────────────────────────┘│          │                │
│                                                 │          │                │
│  ┌──────────────────┐  ┌───────────────────────┐│          │                │
│  │ ExtensionManager │  │ ServerDirective       ││          │                │
│  │ (Singleton)      │  │ Dispatcher            ││          │                │
│  │                  │  │ (SSE broadcast)       ││          │                │
│  │ AdapterRunner    │  └───────┬───────────────┘│          │                │
│  │ NdpRunner        │          │                │          │  PRE-BUILT UI │
│  │ Builtins (7)     │          │  SSE Push      │          │◄──────────────┤
│  │ Custom Extensions│          │  refreshPage   │          │ web_app/ dir  │
│  │ CACHED_EXTENSIONS│          ▼                │          │ (Angular      │
│  └──────────────────┘    ┌──────────────┐       │          │  static files)│
│                          │ Client (UI)  │       │          │               │
│  ┌──────────────────┐    │ EventSource  │       │          │               │
│  │ Watchdog Observer│    │ listens SSE  │       │          │               │
│  │ (--watch)        │    └──────────────┘       │          │               │
│  └──────────────────┘                          │          │               │
└─────────────────────────────────────────────────┘          │               │
           │                                                  │               │
           ▼                                                  ▼               │
┌──────────────────────┐                    ┌──────────────────────────┐     │
│  C++ BUILT-IN ADAPTER │                   │    ANGULAR UI (Angular 17+) │     │
│  (Bazel → pybind11)  │                    │                            │     │
│                      │                    │  ┌───────────────────────┐ │     │
│  models_to_json_main │                    │  │ HomePage              │ │     │
│  ├─ MLIR path        │                    │  │ model loading/upload  │ │     │
│  │  SavedModel→Mlir  │                    │  └──────────┬────────────┘ │     │
│  │  FlatBuffer→Mlir  │                    │             │              │     │
│  │  MlirToGraph      │                    │  ┌──────────▼────────────┐ │     │
│  └─ Direct path      │                    │  │ ModelGraphVisualizer  │ │     │
│     FlatBuffer→JSON  │                    │  │ (core component)      │ │     │
│     SavedModel→JSON  │                    │  └──────────┬────────────┘ │     │
│     HLO→JSON         │                    │             │              │     │
└──────────────────────┘                    │  ┌──────────▼────────────┐ │     │
                                            │  │ WebGL Renderer         │ │     │
                                            │  │ (3923 lines)           │ │     │
                                            │  │ Three.js scene+canvas  │ │     │
                                            │  ├────────────────────────┤ │     │
                                            │  │ Web Worker             │ │     │
                                            │  │ GraphProcessor + Dagre │ │     │
                                            │  └────────────────────────┘ │     │
                                            │                            │     │
                                            │  Services: Extension,       │     │
                                            │  ModelLoader, Settings,     │     │
                                            │  Theme, URL, ServerDirector │     │
                                            └────────────────────────────┘     │
                                                                              │
                                                                              │
            ┌─────────────────────┐                                           │
            │ CUSTOM EXTENSIONS   │                                           │
            │ (Adapter / NDP)     │                                           │
            │ Python packages     │                                           │
            └─────────────────────┘                                           │
```

---

## Architecture Diagram 2: Model Conversion Pipeline (C++)

```
                          ┌────────────────────────────┐
                          │   models_to_json_main.cc    │
                          │   CLI: --model, --output,   │
                          │   --disable_mlir,           │
                          │   --const_element_count_limit│
                          └─────────────┬──────────────┘
                                        │
                          ┌─────────────▼──────────────┐
                          │   models_to_json_lib.cc     │
                          │   Format Detection + Dispatch│
                          └──┬───────────────┬─────────┘
                             │               │
              ┌──────────────▼──┐     ┌──────▼────────────────────┐
              │   MLIR PATH     │     │     DIRECT PATH            │
              │ (if !disable_mlir)│    │                            │
              └─────────────────┘     └────────────────────────────┘

═══════════════════════ MLIR PATH ═══════════════════════

  ┌───────────────┐     ┌────────────────┐     ┌──────────────────┐
  │  SavedModel   │     │ TFLite (.tflite)│     │ MLIR File        │
  │  (directory)  │     │                │     │ (.mlir/.mlirbc)  │
  └───────┬───────┘     └───────┬────────┘     └────────┬─────────┘
          │                     │                       │
          ▼                     ▼                       ▼
  ┌─────────────────┐  ┌─────────────────┐  ┌─────────────────────────┐
  │ TF1: SavedModel │  │ FlatBufferToMlir│  │ parseSourceString()     │
  │ SignatureDefsTo │  │   → TFLite      │  │ registers dialects:     │
  │ MlirImport      │  │   dialect MLIR  │  │ TF, TFLite, StableHLO,  │
  │                 │  │                 │  │ TOSA, quant, shape, etc.│
  │ TF2: SavedModel │  └─────────────────┘  └─────────────────────────┘
  │ ObjectGraphTo   │
  │ MlirImport      │  JAX Special Case:
  └────────┬────────┘  HasXlaCallModule() → ConvertToStablehloModule()
           │              rename-entry-points + legalize-tf-xla-call
           │
           ▼
  ┌─────────────────────────────────────────────┐
  │           MLIR Module                        │
  │  (dialects: tf, tfl, stablehlo, tosa, ...)  │
  └─────────────────────┬───────────────────────┘
                        │
                        ▼
  ┌─────────────────────────────────────────────────────┐
  │  translate_helpers.cc: MlirToGraph()                 │
  │                                                      │
  │  MlirToGraph(module)                                 │
  │    └── Walk all func ops                            │
  │         └── FuncOpToSubgraph(funcOp)                │
  │              ├── Add graph input nodes (args)       │
  │              ├── Walk all operations in body        │
  │              │   └── AddNode(op) per dialect:       │
  │              │       ├─ TF: NameLoc from fused loc │
  │              │       ├─ TFLite: tensor names       │
  │              │       └─ StableHLO: NameLoc + JAX   │
  │              │           debug info attrs          │
  │              ├── Add op attributes                  │
  │              ├── Connect edges via operands         │
  │              └── Handle nested regions:             │
  │                  stablehlo.while → hierarchical     │
  │                  stablehlo.if   → subgraphs         │
  │                  stablehlo.reduce                  │
  └─────────────────────────────────────────────────────┘

══════════════════════ DIRECT PATH ═══════════════════════

  ┌──────────────────────┐    ┌───────────────────────┐    ┌────────────────────┐
  │ TFLite FlatBuffer    │    │ SavedModel (directory) │    │ HLO Computation    │
  └──────────┬───────────┘    └───────────┬───────────┘    └─────────┬──────────┘
             │                            │                          │
             ▼                            ▼                          ▼
  ┌───────────────────────┐  ┌─────────────────────────┐  ┌────────────────────┐
  │direct_flatbuffer_     │  │direct_saved_model_      │  │direct_hlo_         │
  │to_json_graph_convert  │  │to_json_graph_convert    │  │to_json_graph_convert│
  │                       │  │                         │  │                    │
  │ FlatBufferModelAbsl   │  │ ReadSavedModel /        │  │ HloAdapterOption:  │
  │ Error loading         │  │ ReadBinaryProto/Text    │  │ get_tuple_element_ │
  │                       │  │                         │  │ folding = true     │
  │ Extract:              │  │ NodeDef → graph nodes   │  │ hide_async_collect │
  │ - subgraphs           │  │ Input string → edges    │  │ param = true       │
  │ - operators           │  │ NodeDef attrs           │  │                    │
  │ - tensors + buffers   │  │ FunctionDefs→subgraphs  │  │ NodeFilter lambda  │
  │                       │  │                         │  │ allows radius-     │
  │ Special nodes:        │  │                         │  │ based filtering    │
  │ - GraphInputs         │  │                         │  │                    │
  │ - GraphOutputs        │  │                         │  │ Nodes: opcode,     │
  │ - pseudo_const        │  │                         │  │ shape, metadata    │
  │                       │  │                         │  │ Edges: operand-    │
  │ EdgeInfo map:         │  │                         │  │ user relationships │
  │ tensor_idx→{src,      │  │                         │  │                    │
  │ srcOutput, tgtInput}  │  │                         │  │ Hierarchy: computa │
  │                       │  │                         │  │ tion→fusion→nested │
  │ Attaches: tensor      │  │                         │  │                    │
  │ names, shapes,        │  │                         │  │                    │
  │ quantization params   │  │                         │  │                    │
  └───────────┬───────────┘  └─────────────┬───────────┘  └──────────┬─────────┘
              │                            │                          │
              └────────────────────────────┼──────────────────────────┘
                                           │
                              ┌────────────▼────────────┐
                              │  GraphNodeBuilder        │
                              │  (C++ builder pattern)   │
                              │  .SetNodeId("n0")        │
                              │  .SetLabel("Conv2D")     │
                              │  .AddEdge("src","0","1") │
                              │  .AddNodeAttr("pad","S") │
                              │  .Build()               │
                              └────────────┬────────────┘
                                           │
                              ┌────────────▼────────────┐
                              │   JSON Subgraph Schema   │
                              │   (formats/schema_      │
                              │    structs.h)            │
                              │   → ModelExplorerGraphs  │
                              └─────────────────────────┘
```

---

## Architecture Diagram 3: Extension System Auto-Registration

```
                    ┌────────────────────────────────────────────────┐
                    │      ExtensionClassProcessor (metaclass)        │
                    │                                                │
                    │  extension_registry = {                        │
                    │    "module.ClassName" → {type, cls, metadata}  │
                    │  }                                             │
                    │                                                │
                    │  IGNORE_CLASS_NAMES = ['Extension',            │
                    │                       'Adapter',               │
                    │                       'NodeDataProvider']      │
                    └────────┬───────────────────────────────────────┘
                             │
                             │ metaclass for
                             ▼
                    ┌────────────────────────┐
                    │    Extension (base)     │
                    │ metadata: ExtensionMetadata│
                    └───────┬────────┬───────┘
                            │        │
              ┌─────────────▼─┐  ┌──▼────────────────────┐
              │   Adapter     │  │  NodeDataProvider      │
              │               │  │                        │
              │ metadata:     │  │ metadata:              │
              │ AdapterMetadata│  │ NodeDataProviderMetadata│
              │ + fileExts[]  │  │ + icon, filter         │
              │               │  │                        │
              │ convert(      │  │ get_config_editors(id) │
              │  model_path,  │  │ run(provider_id,       │
              │  settings)    │  │   model_path, graph_id,│
              │  → MEGraphs   │  │   config_values, graph)│
              └───────────────┘  │  → NodeDataProviderRes │
                                 └────────────────────────┘

                      AUTO-REGISTRATION FLOW:
                      ═════════════════════

  Python module imported (e.g. "builtin_tflite_flatbuffer_adapter")
         │
         ▼
  class TfliteFlatbufferAdapter(Adapter):  ← class definition executes
         │
         ▼
  ExtensionClassProcessor.__init__(cls, name, bases, attrs) fires
         │
         ├── name not in IGNORE_CLASS_NAMES?
         │   ├── YES: walk bases → find "Adapter" → type='adapter'
         │   │       check no duplicate id
         │   │       store in extension_registry:
         │   │         "model_explorer.builtin_tflite_flatbuffer.TfliteFlatbufferAdapter"
         │   │         → {type:'adapter', cls:TfliteFlatbufferAdapter, metadata:{...}}
         │   └── NO:  skip (ignore base classes)
         │
         ▼
  ExtensionManager._import_extensions()
         │
         ├── For builtin modules: import_module(module, 'model_explorer')
         ├── For custom modules:  import_module('{module}.main', 'model_explorer')
         │
         ▼
  Read ExtensionClassProcessor.get_registry()
         │
         ▼
  Create RegisteredExtension(metadata, type, cls) per entry
         │
         ▼
  Cache in CACHED_REGISTERED_EXTENSIONS for server reuse


        BUILT-IN ADAPTER MODULES (extension_manager.py:32-41):
        ═══════════════════════════════════════════════════════════

  .builtin_tflite_flatbuffer_adapter    →  TFLite direct (C++)
  .builtin_tflite_mlir_adapter          →  TFLite via MLIR (C++)
  .builtin_tf_mlir_adapter              →  TF via MLIR (C++)
  .builtin_tf_direct_adapter            →  TF direct (C++)
  .builtin_graphdef_adapter             →  GraphDef (C++)
  .builtin_pytorch_exportedprogram_adapter →  PyTorch (Pure Python)
  .builtin_mlir_adapter                 →  MLIR generic (C++)

  Fallback (if ai_edge_model_explorer_adapter not installed):
    Only .builtin_pytorch_exportedprogram_adapter is loaded.
```

---

## Architecture Diagram 4: Server Startup & Operation Modes

```
                ┌───────────────────────────────────────────────────────┐
                │              Entry Points                              │
                ├──────────────┬──────────────────┬─────────────────────┤
                │     CLI      │   Python API     │    Notebook         │
                │ model-explorer │ model_explorer   │                    │
                │   cmdline.py  │  .visualize()    │  colab / ipython   │
                └──────┬───────┴────────┬─────────┴──────────┬──────────┘
                       │                │                    │
                       ▼                ▼                    ▼
                ┌───────────────────────────────────────────────────────┐
                │             server.start()                            │
                └───────────────────────────────────────────────────────┘
                                         │
                    ┌────────────────────┼────────────────────┐
                    │ YES                │                    │ NO
                    ▼                    │                    ▼
        ┌───────────────────┐            │          ┌────────────────────┐
        │ Server Reuse Mode │            │          │ Fresh Server Mode  │
        │                   │            │          │                    │
        │ ServerDirector    │            │          │ 1. Auto-select port│
        │ .update_config()  │            │          │    (8080→8099 or   │
        │                   │            │          │     random)        │
        │ POST /apipost/v1/ │            │          │                    │
        │   update_config   │            │          │ 2. Create Flask app│
        │        │          │            │          │    (werkzeug log   │
        │        ▼          │            │          │     disabled)      │
        │ SSE broadcast     │            │          │                    │
        │ "refreshPage"     │            │          │ 3. Load extensions │
        │        │          │            │          │    ExtensionManager │
        │        ▼          │            │          │    .load_extensions│
        │ UI navigates to   │            │          │                    │
        │ new URL (models   │            │          │ 4. Define routes   │
        │ updated in-place) │            │          │    (16 endpoints)  │
        └───────────────────┘            │          │                    │
                                         │          │ 5. Check mode:    │
                                         │          │                    │
                                         ▼          │                    │
                                    ┌─────────┐     │                    │
                                    │ Colab?  │     │                    │
                                    └────┬────┘     │                    │
                                         │          │                    │
                          ┌──────────────┼──────┐   │                    │
                          │ YES          │      │ NO│                    │
                          ▼              │      ▼   │                    │
                  ┌──────────────┐       │ ┌────────┴──────────────────┐ │
                  │ Colab Mode   │       │ │ Standalone Mode           │ │
                  │              │       │ │                           │ │
                  │ 1. Pick      │       │ │ 1. Setup watchdog if      │ │
                  │    random port│      │ │    --watch specified      │ │
                  │              │       │ │                           │ │
                  │ 2. app.run() │       │ │ 2. app.run() in thread    │ │
                  │    in thread │       │ │    (daemon)               │ │
                  │              │       │ │                           │ │
                  │ 3. Embed     │       │ │ 3. Wait for health check  │ │
                  │    via JS:   │       │ │    GET /check_health      │ │
                  │    kernel    │       │ │    → "model_explorer_ok"  │ │
                  │    .proxyPort│       │ │                           │ │
                  │    → iframe │       │ │ 4. Open browser            │ │
                  │              │       │ │    (unless --no-open)     │ │
                  │ 4. Show      │       │ │                           │ │
                  │    reminder  │       │ │ 5. Check new version      │ │
                  │    message   │       │ │    (PyPI, async thread)   │ │
                  └──────────────┘       │ │                           │ │
                                         │ │ 6. Keep alive loop:       │ │
                                         │ │    while server alive:    │ │
                                         │ │      sleep(1)             │ │
                                         │ │    Ctrl+C → stop server   │ │
                                         │ │    cleanup uploaded dirs  │ │
                                         │ └───────────────────────────┘ │
                                         └───────────────────────────────┘
```

---

## Architecture Diagram 5: Model Loading Flow (Frontend)

```
  User Action: Upload file / Enter path / URL param
         │
         ▼
  ┌────────────────────────────────────────────────────────────────┐
  │ HomePage.loadModels(modelItem: ModelItem)                      │
  └────────────────────────────────────────────────────────────────┘
         │
         ▼
  ┌────────────────────────────────────────────────────────────────┐
  │ ModelLoaderService.loadModel(modelItem)                        │
  │                                                                │
  │ modelItem.type determines path:                                │
  │                                                                │
  │ ┌─ FILE_PATH ──────────────────────────────────────────────┐  │
  │ │ 1. Notify server: GET /api/v1/notify_user_provided_model_ │  │
  │ │    path?path=...  (enables --watch if specified)         │  │
  │ │                                                          │  │
  │ │ 2. If adapterId == 'builtin_json':                       │  │
  │ │    ├─ GET /api/v1/read_text_file?path=...               │  │
  │ │    ├─ JSON.parse(fileContent)                           │  │
  │ │    └─ processJson(fileName, graphs)                     │  │
  │ │       → in-browser processing                           │  │
  │ │                                                          │  │
  │ │ 3. Else (any other adapter):                             │  │
  │ │    └─ sendConvertRequest(modelItem, filePath, delete=false)│  │
  │ └──────────────────────────────────────────────────────────┘  │
  │                                                                │
  │ ┌─ LOCAL / GRAPH_JSONS_FROM_SERVER ────────────────────────┐  │
  │ │ 1. Upload file if needed:                                │  │
  │ │    POST /apipost/v1/upload (FormData)                    │  │
  │ │    → {path: "/tmp/xxx/model.tflite"}                     │  │
  │ │                                                          │  │
  │ │ 2. If GRAPH_JSONS_FROM_SERVER:                           │  │
  │ │    GET /api/v1/load_graphs_json?graph_index=N            │  │
  │ │    → parse directly                                      │  │
  │ │                                                          │  │
  │ │ 3. If adapterId == 'builtin_json':                       │  │
  │ │    └─ processUploadedJsonFile(file)                      │  │
  │ │       → client-side JSON processing                      │  │
  │ │                                                          │  │
  │ │ 4. Else:                                                 │  │
  │ │    └─ sendConvertRequest(modelItem, path, delete=true)   │  │
  │ └──────────────────────────────────────────────────────────┘  │
  │                                                                │
  │ sendConvertRequest():                                          │
  │   ExtensionService.sendCommandToExtension({                    │
  │     cmdId: 'convert',                                         │
  │     extensionId: 'builtin_tflite_flatbuffer_adapter',         │
  │     modelPath: '/tmp/xxx/model.tflite',                       │
  │     settings: {...},  ← from SettingsService                  │
  │     deleteAfterConversion: true/false                         │
  │   })                                                          │
  │     │                                                         │
  │     ├── Internal Colab: GET /api/v1/send_command?json=...     │
  │     └── External:      POST /apipost/v1/send_command (JSON)   │
  │                         ↑                                     │
  │                   Server: ExtensionManager.run_cmd()           │
  │                   → AdapterRunner.run_adapter()               │
  │                   → Adapter.convert(model_path, settings)     │
  │                   → returns ModelExplorerGraphs               │
  │                                                                │
  │ Result: GraphCollection[]                                      │
  │   {label, graphs: [{id, nodes: [...], ...}], graphSorting}    │
  └────────────────────────────────────────────────────────────────┘
         │
         ▼
  ┌────────────────────────────────────────────────────────────────┐
  │ AppService.addGraphCollections(collections)                    │
  │   ├── Auto-select graph with most nodes                       │
  │   └── Or restore from initialUiState                          │
  └────────────────────────────────────────────────────────────────┘
         │
         ▼
  WorkerService → WorkerEventType.PROCESS_GRAPH_REQ → [Web Worker]
```

---

## Architecture Diagram 6: Web Worker Graph Processing Pipeline

```
                        ┌──────────────────────────────────────────┐
                        │          Web Worker (worker.ts)           │
                        │                                          │
                        │  MODEL_GRAPHS_CACHE: {                   │
                        │    "<rendererId><graphId>" → ModelGraph  │
                        │  }                                       │
                        │                                          │
                        │  Event Types handled:                    │
                        │  • PROCESS_GRAPH_REQ                     │
                        │  • EXPAND_GROUP_NODE_REQ                 │
                        │  • COLLAPSE_GROUP_NODE_REQ               │
                        │  • EXPAND_OR_COLLAPSE_GROUP_NODE_REQ     │
                        │  • RELAYOUT_GRAPH_REQ                    │
                        │  • LOCATE_NODE_REQ                       │
                        │  • PREPARE_POPUP_REQ                     │
                        │  • UPDATE_MODEL_GRAPH_CACHE_WITH_...     │
                        └────────────┬─────────────────────────────┘
                                     │
         ┌───────────────────────────▼──────────────────────────────────┐
         │          GraphProcessor.processGraph(inputGraph)             │
         │          (graph_processor.ts, 872 lines)                     │
         └──────────────────────────────────────────────────────────────┘
                                     │
                ┌────────────────────┼──────────────────────┐
                ▼                    ▼                      ▼
  ┌──────────────────────┐ ┌──────────────────┐ ┌────────────────────┐
  │ createNodesAndEdges()│ │organizeNsRelatio │ │organizeLayoutRelati│
  │                      │ │nships()          │ │onships()           │
  │ Input GraphNode[]→   │ │                  │ │                    │
  │ ├─ OpNode per node   │ │ For each OpNode: │ │ Compute inter-group │
  │ │  label, id, nsParts│ │  Split namespace │ │ edge connections    │
  │ │  attrs, edges,     │ │  into parts      │ │ for layout          │
  │ │  inputsMetadata,   │ │  (a/b/c→['a','b',│ │ calculations       │
  │ │  outputsMetadata   │ │   'c'])          │ │                    │
  │ │                    │ │                  │ │                    │
  │ └─ GroupNode per     │ │  Find or create  │ │                    │
  │    unique ns level   │ │  ancestor Group  │ │                    │
  │                      │ │  Nodes for each  │ │                    │
  │ Skip nodes matching  │ │  level           │ │                    │
  │ nodeLabelsToHide     │ │                  │ │                    │
  └──────────────────────┘ │  Set parent/anc  │ └────────────────────┘
                           │  estor IDs       │
                           └──────────────────┘
                                     │
                    ┌────────────────▼──────────────────┐
                    │ splitGroupNodes()                  │
                    │                                    │
                    │ If group children count >          │
                    │ groupNodeChildrenCountThreshold:   │
                    │   Split into sections              │
                    │   (sectionIndex / totalSections)   │
                    └────────────────┬──────────────────┘
                                     │
                    ┌────────────────▼──────────────────┐
                    │ layoutTopLevel()                  │
                    │   ↓ calls                          │
                    │ GraphLayout.layoutTopLevel(modelGraph)│
                    │   → recursive: top, then each      │
                    │     expanded group                │
                    └────────────────┬──────────────────┘
                                     │
                    ┌────────────────▼──────────────────┐
                    │ countDescendants()                 │
                    │   Recursive counting:              │
                    │   ├─ descendantOpNodeIds           │
                    │   └─ descendantGroupNodeIds        │
                    └────────────────────────────────────┘
                                     │
                                     ▼
                         ModelGraph (fully processed)
                         Returns via PROCESS_GRAPH_RESP


═══════════════  GraphLayout (Dagre) - Detailed  ═══════════════

  GraphLayout.layoutTopLevel(modelGraph):
    │
    ├── 1. Configure: nodeSep, rankSep, edgeSep, margins
    │
    ├── 2. Build layout graph:
    │       DagreNode per OpNode/GroupNode (with approximate sizes)
    │       DagreEdge per layout connection
    │
    ├── 3. dagre.layout(g) → computes (x, y) for each node
    │
    ├── 4. Apply positions: node.x, node.y = dagre output
    │
    ├── 5. Route edges: compute curved paths around nodes
    │       (Catmull-Rom or Bezier curves)
    │
    ├── 6. Resize group nodes to contain all children
    │
    └── Recurse into each expanded GroupNode:
          GraphLayout.layoutGroupNode(modelGraph, groupNodeId)
            → layout children, resize group, propagate to parents


═══════════════  GraphExpander - Collapse  ═══════════════

  collapseGroupNode(modelGraph, groupNodeId):
    │
    ├── groupNode.expanded = false
    ├── Clear edge data for this group
    ├── Resize group to collapsed size
    ├── Relayout parent groups upward
    ├── relayout = GraphLayout.layoutTopLevel(modelGraph)
    └── Update node offsets


═══════════════  GraphExpander - Expand  ═══════════════

  expandGroupNode(modelGraph, groupNodeId):
    │
    ├── groupNode.expanded = true
    ├── Layout children:
    │   GraphLayout.layoutGroupNode(modelGraph, groupNodeId)
    │     → children get positions relative to parent
    │
    ├── Resize group to contain its children
    ├── Propagate size changes upward through ancestors
    ├── Relayout root: GraphLayout.layoutTopLevel(modelGraph)
    └── Update node offsets
```

---

## Architecture Diagram 7: WebGL Rendering Pipeline

```
  ModelGraph (from Worker, all nodes have positions)
         │
         ▼
  ┌──────────────────────────────────────────────────────────────────┐
  │  WebglRenderer.render(modelGraph)                                │
  │  (webgl_renderer.ts, 3923 lines)                                 │
  └──────────────────────────────────────────────────────────────────┘
         │
         ▼
  ┌──────────────────────────────────────────────────────────────────┐
  │  Step 1: collectNodesAndEdgesToRender()                          │
  │          Determine visible set: only expanded layers + root      │
  │          Skip nodes in collapsed groups                          │
  └──────────────────────────────────────────────────────────────────┘
         │
         ▼
  ┌──────────────────────────────────────────────────────────────────┐
  │  Step 2: Create Three.js Meshes                                   │
  │                                                                   │
  │  ┌───────────────────────┐  ┌───────────────────────┐            │
  │  │ WebglRoundedRectangles│  │ WebglTexts            │            │
  │  │                       │  │                       │            │
  │  │ Instanced GPU buffers │  │ Texture atlas → quads │            │
  │  │ Rounded corners via   │  │ Font sizing per label  │            │
  │  │ custom shader geometry│  │ GPU-accelerated text  │            │
  │  └───────────────────────┘  └───────────────────────┘            │
  │                                                                   │
  │  ┌───────────────────────────────────────────────────────┐       │
  │  │ WebglEdges                                             │       │
  │  │ Curved paths (Bezier/Catmull-Rom) around nodes         │       │
  │  │ Arrow heads at target ends                             │       │
  │  └───────────────────────────────────────────────────────┘       │
  └──────────────────────────────────────────────────────────────────┘
         │
         ▼
  ┌──────────────────────────────────────────────────────────────────┐
  │  Step 3: Apply Styles & Highlights                                │
  │                                                                   │
  │  ┌──────────────────────────────────────────────────────────┐    │
  │  │ NodeStylerService: rule-based coloring                   │    │
  │  │   match by attrs, label, namespace regex → bgColor       │    │
  │  ├──────────────────────────────────────────────────────────┤    │
  │  │ NDP Service: node data overlay colors                     │    │
  │  │   value → gradient (green→yellow→red) or bgColor         │    │
  │  ├──────────────────────────────────────────────────────────┤    │
  │  │ Identical Layer Service: blue bg for identical groups    │    │
  │  │   --me-identical-group-bg-color                          │    │
  │  ├──────────────────────────────────────────────────────────┤    │
  │  │ Search Results Service: yellow highlight                 │    │
  │  │   --me-search-results-highlight-color                    │    │
  │  ├──────────────────────────────────────────────────────────┤    │
  │  │ Subgraph Selection Service: subgraph export states       │    │
  │  └──────────────────────────────────────────────────────────┘    │
  └──────────────────────────────────────────────────────────────────┘
         │
         ▼
  ┌──────────────────────────────────────────────────────────────────┐
  │  Step 4: IO Highlighting (on node selection)                      │
  │                                                                   │
  │  Selected node → WebglRendererIoHighlightService.highlight():     │
  │                                                                   │
  │    Traverse backward through incoming edges:                      │
  │      color = --me-incoming-edge-color (green #009e73)            │
  │      text color = --me-incoming-edge-text-color                  │
  │                                                                   │
  │    Traverse forward through outgoing edges:                       │
  │      color = --me-outgoing-edge-color (orange #d55e00)           │
  │      text color = --me-outgoing-edge-text-color                  │
  │                                                                   │
  │    All other edges → dimmed: --me-edge-dimmed-color (#eaeaea)    │
  └──────────────────────────────────────────────────────────────────┘
         │
         ▼
  ┌──────────────────────────────────────────────────────────────────┐
  │  Step 5: scene.render()                                           │
  │                                                                   │
  │  WebglRendererThreejsService (Three.js wrapper):                  │
  │    • OrthographicCamera                                          │
  │    • d3.zoom for pan/zoom transform                               │
  │    • WebGLRenderer with high-quality pixel ratio                  │
  │                                                                   │
  │  Event handling:                                                  │
  │    • Space → zoomToFit()                                         │
  │    • Ctrl/Cmd+F → open search bar                                 │
  │    • Click node → select → show info panel + IO highlight         │
  │    • Click group toggle → expand/collapse → Worker → re-render    │
  │    • Drag → d3.zoom.translate                                     │
  │    • Scroll/Pinch → d3.zoom.scale                                 │
  │    • Drop file → read JSON → add node data overlay                │
  └──────────────────────────────────────────────────────────────────┘
         │
         ▼
      Canvas (screen output)
```

---

## Architecture Diagram 8: NDP (Node Data Provider) Flow

```
  User clicks "Run" on an NDP extension in UI
         │
         ▼
  ┌──────────────────────────────────────────────────────────────────┐
  │  NdpExtensionsPanel → open RunNdpExtensionDialog                 │
  │                                                                   │
  │  1. Get config editors:                                          │
  │     ExtensionService.sendCommandToExtension({                    │
  │       cmdId: 'get_config_editors',                               │
  │       extensionId: 'my_ndp'                                     │
  │     })                                                           │
  │       → Server → NdpRunner → NDP.get_config_editors(provider_id)│
  │       → GetConfigEditorsResult(configEditors: [                   │
  │           TextInputConfigEditor(key, label, defaultValue),        │
  │           NumberInputConfigEditor(...),                          │
  │           DropdownConfigEditor(...)                              │
  │         ])                                                       │
  │                                                                   │
  │  2. User fills in config values through UI                       │
  └──────────────────────────────────────────────────────────────────┘
         │
         ▼
  ┌──────────────────────────────────────────────────────────────────┐
  │  NodeDataProviderExtensionService.runNdpExtension()               │
  │                                                                   │
  │  ExtensionService.sendCommandToExtension({                        │
  │    cmdId: 'run',                                                 │
  │    extensionId: 'my_ndp',                                        │
  │    modelPath: '/path/to/model.tflite',                           │
  │    graphId: 'graph_0',                                           │
  │    configValues: {unit: 'ms', threshold: '1.0'},                 │
  │    graph: current Graph (not available in internal colab)        │
  │  })                                                              │
  └──────────────────────────────────────────────────────────────────┘
         │
         ▼
  ┌──────────────────────────────────────────────────────────────────┐
  │  Server: NdpRunner.run_ndp()                                      │
  │                                                                   │
  │  1. Find extension by ID                                         │
  │  2. Call NDP.run(provider_id, model_path, graph_id,              │
  │                  config_values, graph)                           │
  │  3. Returns NodeDataProviderResult with:                          │
  │     result: GraphNodeData = {                                    │
  │       nodeKeyToNodeDataResult: {                                 │
  │         "node_0": {value: 0.5, bgColor: "#00ff00"},             │
  │         "node_1": {value: 2.3, bgColor: "#ff6600"},             │
  │         ...                                                      │
  │       },                                                         │
  │       thresholds: {green: 0, yellow: 1.0, red: 3.0},           │
  │       gradient: {start: "#00ff00", end: "#ff0000"},             │
  │       displayOptions: {unit: 'ms', precision: 2}                │
  │     }                                                            │
  └──────────────────────────────────────────────────────────────────┘
         │
         ▼
  ┌──────────────────────────────────────────────────────────────────┐
  │  Frontend: NodeDataProviderExtensionService                       │
  │                                                                   │
  │  addRun(runId, name, providerId, modelGraph, nodeData, clear)     │
  │    ├── Store result in signal-based cache                         │
  │    ├── Apply to Renderer:                                         │
  │    │   WebglRendererNdpService.applyNodeData()                    │
  │    │     ├── Map values → colors via gradient/thresholds         │
  │    │     ├── Render color bars on nodes                          │
  │    │     ├── Compute summary on group nodes (min/max/avg)        │
  │    │     └── Update legend panel                                 │
  │    └── Update NodeDataProviderSummaryPanel                        │
  └──────────────────────────────────────────────────────────────────┘
```

---

## Architecture Diagram 9: Server Reuse & SSE Push

```
  FIRST CALL:                                     SECOND CALL:
  model_explorer.visualize(['model1.tflite'])     model_explorer.visualize(
                                                    ['model2.tflite'],
  ┌───────────────────────────────────┐            reuse_server=True)
  │ server.start()                    │              │
  │  ├── Port scan 8080-8099         │              ▼
  │  │   → port 8080 available       │    ┌─────────────────────────────┐
  │  ├── Load extensions             │    │ config.set_reuse_server()   │
  │  ├── Create Flask app            │    │                             │
  │  ├── Start in thread             │    │ if !port: scan 8080→8099    │
  │  │   app.run(host, port=8080)   │    │   GET /check_health         │
  │  ├── Wait health check           │    │   → "model_explorer_ok"    │
  │  │   → http://localhost:8080/   │    │   → found port 8080         │
  │  ├── Open browser               │    │                             │
  │  │   /?data={"models":[...]}    │    └──────────────┬──────────────┘
  │  └── Keep alive                  │                  │
  └───────────────────────────────────┘                  ▼
                                                ┌─────────────────────────┐
                                                │ ServerDirector          │
                                                │ (server_director.py)    │
                                                │                         │
                                                │ 1. Get transferrable    │
                                                │    data from new config │
                                                │ 2. POST to server:      │
                                                │    /apipost/v1/         │
                                                │      update_config      │
                                                └───────────┬─────────────┘
                                                            │
  ┌───────────────────────────────────────────────────────────────┐
  │  Server receives POST /apipost/v1/update_config               │
  │                                                                │
  │  config.set_transferrable_data(request.json)                   │
  │    → update graphs_list, model_sources, node_data_sources     │
  │                                                                │
  │  server_directive_dispatcher.broadcast(json.dumps({           │
  │    name: 'refreshPage',                                       │
  │    url: '/?data={new_models_encoded}'                         │
  │  }))                                                          │
  └───────────────────────────┬───────────────────────────────────┘
                              │
                              ▼
  ┌───────────────────────────────────────────────────────────────┐
  │  ServerDirectiveDispatcher                                     │
  │                                                                │
  │  listener_queues: [queue1, queue2, ...]  ← one per SSE client │
  │                                                                │
  │  broadcast(msg):                                               │
  │    for q in listener_queues:                                   │
  │      q.put(msg)                                                │
  └───────────────────────────┬───────────────────────────────────┘
                              │
                              ▼
  ┌───────────────────────────────────────────────────────────────┐
  │  Client SSE Connection (/apistream/server_director)            │
  │                                                                │
  │  ServerDirectorService (Angular service):                      │
  │    const eventSource = new EventSource(                        │
  │      'http://localhost:8080/apistream/server_director'        │
  │    );                                                         │
  │    eventSource.onmessage = (event) => {                       │
  │      const data = JSON.parse(event.data);                     │
  │      if (data.name === 'refreshPage') {                       │
  │        if (data.url) {                                        │
  │          window.location = data.url;  // navigate to new models│
  │        } else {                                               │
  │          window.location.reload();    // just refresh          │
  │        }                                                      │
  │      }                                                        │
  │    };                                                         │
  └───────────────────────────────────────────────────────────────┘

  Also triggered by --watch mode:
    Watchdog Observer → file changed → _refresh_app_callback()
      → broadcast({"name":"refreshPage","url":""})
      → UI refreshes with updated model
```

---

## Architecture Diagram 10: Custom Element (npm) Integration

```
  ┌─────────────────────────────────────────────────────────────────┐
  │  npm PACKAGE: ai-edge-model-explorer-visualizer                 │
  │                                                                 │
  │  Build: scripts/build_npm.sh                                   │
  │    1. ng build custom_element (Angular Elements)                │
  │    2. ng build model_explorer (standalone visualizer)           │
  │    3. esbuild → browser-compatible bundles                      │
  │    4. Copy worker.js + static_files to output dir              │
  │    5. Assemble package.json structure                          │
  └─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
  ┌─────────────────────────────────────────────────────────────────┐
  │  REGISTRATION (custom_element.ts)                                │
  │                                                                 │
  │  createApplication({                                            │
  │    providers: [provideZoneChangeDetection(), provideAnimations()]│
  │  }).then(appRef => {                                            │
  │    const Constructor = createCustomElement(Wrapper, {            │
  │      injector: appRef.injector                                  │
  │    });                                                          │
  │    customElements.define(                                       │
  │      'model-explorer-visualizer',                              │
  │      Constructor                                               │
  │    );                                                           │
  │  });                                                            │
  │                                                                 │
  │  Window global: window.modelExplorer = {}                       │
  │  Re-exports all common types (GraphCollection, VisualizerConfig,│
  │  enums, etc.) for programmatic usage by consumers               │
  └─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
  ┌─────────────────────────────────────────────────────────────────┐
  │  CONSUMER USAGE (any framework)                                   │
  │                                                                 │
  │  <model-explorer-visualizer id="viz"></model-explorer-visualizer│
  │  <script type="module">                                         │
  │    const viz = document.getElementById('viz');                  │
  │                                                                 │
  │    // Inputs                                                     │
  │    viz.graphCollections = [...];                                │
  │    viz.config = { hideTitleBar: true, edgeColor: '#333' };     │
  │    viz.theme = 'dark';                                         │
  │    viz.nodeDataSources = ['/data/metrics.json'];               │
  │                                                                 │
  │    // Outputs (events)                                          │
  │    viz.addEventListener('titleClicked', ...);                   │
  │    viz.addEventListener('uiStateChanged', e => {                │
  │      localStorage.setItem('vizState', JSON.stringify(e.detail));│
  │    });                                                          │
  │    viz.addEventListener('selectedNodeChanged', ...);            │
  │    viz.addEventListener('modelGraphProcessed', ...);            │
  │                                                                 │
  │    // Methods                                                    │
  │    viz.selectNode('node_5', 'graph_0', 'MyModel');             │
  │    viz.expandAllLayers();                                       │
  │    viz.collapseAllLayers();                                     │
  │    viz.addNodeAttributes('node_3', {new_attr: 'value'}, 0);    │
  │    viz.replaceGraph(updatedGraph);                              │
  │    viz.forceRerenderGraphs();                                   │
  │  </script>                                                      │
  │                                                                 │
  │  POST-MESSAGE API (iframe integration):                         │
  │  window.postMessage({                                           │
  │    cmd: 'model-explorer-load-node-data-file',                  │
  │    path: '/path/to/data.json'                                  │
  │  });                                                            │
  │  window.postMessage({                                           │
  │    cmd: 'model-explorer-select-node-by-node-id',               │
  │    nodeId: 'node_42'                                           │
  │  });                                                            │
  │  window.postMessage({                                           │
  │    cmd: 'model-explorer-select-node-by-output-tensor-name',    │
  │    tensorName: 'output_0'                                      │
  │  });                                                            │
  └─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
  ┌─────────────────────────────────────────────────────────────────┐
  │  DEMO APPS (src/custom_element_demos/)                          │
  │                                                                 │
  │  vanilla_js/    ← pure JS, no framework                        │
  │  vanilla_ts/    ← TypeScript, no framework                     │
  │  angular/       ← Angular integration (CUSTOM_ELEMENTS_SCHEMA)  │
  │  nextjs/        ← React/Next.js + road-trip example             │
  │                                                                 │
  │  Each demo requires:                                             │
  │    1. npm install ai-edge-model-explorer-visualizer             │
  │    2. Copy worker files to public/ dir                         │
  │    3. Import and use the custom element                         │
  └─────────────────────────────────────────────────────────────────┘
```

---

## Architecture Diagram 11: Data Model Transformation Chain

```
  C++ SIDE (schema_structs.h)         PYTHON SIDE (graph_builder.py)
  ═══════════════════════════         ═══════════════════════════════

  Subgraph                            Graph
  ├─ id                              ├─ id: str
  ├─ nodes: [Node]                   ├─ nodes: list[GraphNode]
  ├─ groupNodeAttributes             ├─ groupNodeAttributes
  ├─ nodeLabelsToHide                ├─ groupNodeConfigs
  └─ layoutConfigs                   ├─ nodeLabelsToHide
                                     ├─ tasksData (edge overlays)
  Node                               └─ layoutConfigs
  ├─ id / label / nodeName
  ├─ namespace                       GraphNode
  ├─ subgraphIds                     ├─ id: str
  ├─ attrs: [{key, value, attrId}]   ├─ label: str
  ├─ edges: [{srcId, srcOutId,       ├─ namespace: str  ← NO label in path
  │           tgtInId}]              ├─ subgraphIds: list[str]
  ├─ inputsMetadata                  ├─ attrs: list[KeyValue]
  ├─ outputsMetadata                 ├─ incomingEdges: list[IncomingEdge]
  └─ appearance                      ├─ outputsMetadata
                                     ├─ inputsMetadata
                                     ├─ style: GraphNodeStyle?
                                     └─ config: GraphNodeConfig?
                                             │
             ┌───────────────────────────────┘
             │ ModelExplorerGraphs (JSON over wire)
             │
             ▼
  TYPESCRIPT SIDE                       TYPESCRIPT SIDE
  (input_graph.ts)                      (model_graph.ts - after Worker)
  ═══════════════════                    ═══════════════════════════════════

  GraphCollection                       ModelGraph
  ├─ label: str                        ├─ id: str
  ├─ graphs: Graph[]                   ├─ nodes: (OpNode|GroupNode)[]
  └─ graphSorting?                     ├─ nodesById: Record<id, ModelNode>
                                       ├─ rootNodes: ModelNode[]
  Graph (+ runtime fields:             ├─ edgesByGroupNodeIds: Record<>
   modelPath, adapterId)               └─ layoutGraphEdges: Record<>
  ├─ id: str
  ├─ nodes: InputGraphNode[]           OpNode extends ModelNode
  └─ ...                               ├─ label, id, nodeStyle
                                       ├─ attrs, inputsMetadata,
                                       │   outputsMetadata
                                       ├─ subgraphIds
                                       ├─ nsParts: string[]
                                       ├─ directParentGroupNodeId
                                       ├─ ancestorGroupNodeIds
                                       ├─ descendantOpNodeIds
                                       ├─ descendantGroupNodeIds
                                       ├─ showOnNodeData
                                       └─ connectedNodes

                                       GroupNode extends ModelNode
                                       ├─ namespace, nsParts
                                       ├─ expanded: boolean
                                       ├─ childrenNodes, childrenNodesSorted
                                       ├─ directParentGroupNodeId
                                       ├─ ancestorGroupNodeIds
                                       ├─ descendantOpNodeIds
                                       ├─ descendantGroupNodeIds
                                       ├─ mergedGroupChildNodes
                                       ├─ sectionIndex, totalSections
                                       ├─ layerCount
                                       └─ layoutDirection (0=TB, 1=LR)
```

---

## Architecture Diagram 12: Configuration Data Flow

```
  ┌─────────────────────────────────────────────────────────────────┐
  │  Configuration Sources                                           │
  ├──────────────────┬──────────────────┬───────────────────────────┤
  │  CLI args        │  Python API      │  URL parameters           │
  │  --model=file    │  .visualize()    │  ?data={%7B%22models%22..}│
  │  --port=8080     │  .visualize_     │                           │
  │  --extensions=x  │    pytorch()     │  Decoded by UrlService:   │
  │  --watch         │  .visualize_     │  {models:[{url,adapterId}]│
  │                  │    from_config() │   nodeData:[...],         │
  └────────┬─────────┴────────┬────────┴──────────────┬────────────┘
           │                  │                       │
           ▼                  ▼                       ▼
  ┌─────────────────────────────────────────────────────────────────┐
  │                ModelExplorerConfig                               │
  │                                                                 │
  │  model_sources: [            node_data_sources: [               │
  │    {url: '/path/model.tflite',                                   │
  │     adapterId?: 'xxx'},        '/path/metrics.json',            │
  │    {url: 'graphs://name/0'}   'node_data://name/0',             │
  │  ]                             ...]                             │
  │                                                                 │
  │  graphs_list: [               node_data_list: [                 │
  │    ModelExplorerGraphs |       NodeData | str                   │
  │    str (JSON string)           ]                                │
  │  ]                                                              │
  │                                                                 │
  │  node_data_target_models: [   reuse_server_host: 'localhost'    │
  │    'model1.tflite',           reuse_server_port: 8080           │
  │    '' (first model)                                             │
  │  ]                                                              │
  └─────────────────────────────────────────────────────────────────┘
           │
           ├─── to_url_param_value() ──→ URL-encoded JSON in browser URL
           │
           ├─── get_transferrable_data() ──→ POST /apipost/v1/update_config
           │                                 (server reuse mode)
           │
           └─── get_model_explorer_graphs(i) ──→ /api/v1/load_graphs_json
                get_node_data(i) ──→ /api/v1/load_node_data

  ┌─────────────────────────────────────────────────────────────────┐
  │  Frontend: VisualizerConfig + Settings                          │
  │                                                                 │
  │  VisualizerConfig (visualizer_config.ts):                       │
  │  ├─ hideTitleBar, hideSearchBar, hideGraphSelector              │
  │  ├─ hideInfoPanel, hideToolBar, hideLegends                     │
  │  ├─ nodeLabelsToHide, nodeAttrsToHide                           │
  │  ├─ groupNodeChildrenCountThreshold, flattenLayers              │
  │  ├─ edgeColor, edgeColorDarkMode, disallowVerticalEdgeLabels    │
  │  ├─ opNodeBgColorLightMode, opNodeBgColorDarkMode              │
  │  ├─ maxConstValueCount, maxEdgeLabelCharCount                  │
  │  ├─ nodeStylerRules: NodeStylerRule[]                           │
  │  └─ viewOnNodeConfig, legendConfig, toolbarConfig               │
  │                                                                 │
  │  Change categories:                                              │
  │    CONFIG_KEYS_CAN_RERENDER (17 keys) → re-render only          │
  │    CONFIG_KEYS_SHOULD_RERUN_ADAPTERS (1 key: maxConstValueCount)│
  │                                                                 │
  │  SettingsService: localStorage-backed persistence                │
  │  ├─ edge_color, edge_color_dark_mode                            │
  │  ├─ edge_label_font_size, info_panel_font_size                  │
  │  ├─ disallow_vertical_edge_labels                                │
  │  ├─ hide_empty_node_data_entries                                │
  │  ├─ highlight_layer_node_inputs_outputs                         │
  │  └─ artifical_layer_node_count_threshold                        │
  └─────────────────────────────────────────────────────────────────┘
```

---

## Architecture Diagram 13: Build System Pipeline

```
  ┌────────────────────────────────────────────────────────────────────┐
  │                        BUILD PIPELINES                              │
  └────────────────────────────────────────────────────────────────────┘

  ═══════════════ C++ ADAPTER BUILD (Bazel) ═══════════════

  src/builtin-adapter/
  ├── WORKSPACE (pigweed, absl, tensorflow, mlir deps)
  ├── BUILD (bazel targets)
  └── python/pip_package/build_pip_package.sh <version>

  Step 1: bazel build -c opt -s --config=monolithic \
            --config=noaws --config=nogcp --config=nohdfs --config=nonccl \
            python/convert_wrapper:_pywrap_convert_wrapper
          → _pywrap_convert_wrapper.so (Linux/macOS)

  Step 2: setup_with_binary.py → platform-specific wheel
          linux-x64 / darwin-x64 / darwin-arm64
          cp39 / cp310 / cp311 / cp312

  Step 3: Output: gen/adapter_pip/dist/*.whl
          → Published as ai-edge-model-explorer-adapter on PyPI


  ═══════════════ PYTHON SERVER BUILD (setuptools) ═══════════════

  src/server/package/
  ├── pyproject.toml (deps: flask, watchdog, requests, portpicker, etc.)
  └── npm run build:ui → outputs to web_app/ dir

  Step 1: npm run build (Angular CLI → web_app/)
  Step 2: python -m build → ai-edge-model-explorer wheel
  Step 3: setuptools includes web_app/** via [tool.setuptools.package-data]


  ═══════════════ ANGULAR UI BUILD (Angular CLI) ═══════════════

  src/ui/angular.json

  npm run start        → dev server (localhost:4200, proxy to Flask)
  npm run build        → production build → web_app/
  npm test             → Karma + Jasmine
  npx tsc --noEmit     → TypeScript type check
  npm run lint         → ESLint


  ═══════════════ NPM CUSTOM ELEMENT BUILD ═══════════════

  src/ui/scripts/build_npm.sh

  Step 1: ng build custom_element
  Step 2: ng build model_explorer
  Step 3: esbuild → browser-compatible bundles (worker.js, main.js)
  Step 4: Copy static_files (worker_deps.js containing dagre)
  Step 5: Assemble in custom_element_npm/ dir
  Step 6: Output: ai-edge-model-explorer-visualizer npm package


  ═══════════════ CI/CD (GitHub Actions) ═══════════════

  formatting.yml:
    on: pull_request
    run: bash ci/code_style_check.sh

  build_single.yml:
    on: workflow_dispatch
    params: runner (ubuntu/macos), python (3.9-3.12), version

  build_all_adapters.yml:
    on: workflow_dispatch
    params: version
    builds all platforms × all Python versions
    uploads as GitHub release assets (tag: adapter-v{version})
```

---

## Architecture Diagram 14: PyTorch Adapter Implementation (No Forward Pass Required)

```
═══════════════════════════════════════════════════════════════════════════════
                    PYTORCH ADAPTER: TWO-PHASE ARCHITECTURE
═══════════════════════════════════════════════════════════════════════════════

┌─────────────────────────────────────────────────────────────────────────────┐
│  PHASE 1: User Exports Model (Symbolic Tracing, NOT Eager Execution)       │
│                                                                             │
│  torch.export.export(model, example_inputs)                                 │
│                                                                             │
│  ┌─────────────────────────────────────────────────────────────────────┐    │
│  │  What happens:                                                      │    │
│  │  • Symbolic tracing with FakeTensors (record shape/type, no memory) │    │
│  │  • Record operation sequence (aten.conv2d.default, aten.linear, etc)│    │
│  │  • Record parameter values (weights, biases) from state_dict        │    │
│  │  • Record tensor shapes and dtypes                                  │    │
│  │  • Record module hierarchy (nn_module_stack)                        │    │
│  │                                                                     │    │
│  │  Result: ExportedProgram containing static FX Graph                 │    │
│  └─────────────────────────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  PHASE 2: Model Explorer Reads Graph (Zero Execution)                       │
│                                                                             │
│  PytorchExportedProgramAdapterImpl.convert()                                │
│                                                                             │
│  ┌─────────────────────────────────────────────────────────────────────┐    │
│  │  What happens:                                                      │    │
│  │  • Read FX Graph nodes (torch.fx.Node)                              │    │
│  │  • Extract node labels (operation names)                            │    │
│  │  • Extract hierarchy from nn_module_stack metadata                  │    │
│  │  • Build incoming edges (topology)                                  │    │
│  │  • Read node attributes (args, kwargs)                              │    │
│  │  • Read output metadata (shape, dtype from meta['val'])             │    │
│  │                                                                     │    │
│  │  Result: ModelExplorerGraphs (JSON format)                          │    │
│  └─────────────────────────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────────────────────┘


═══════════════════════════════════════════════════════════════════════════════
                    DETAILED CONVERSION FLOW
═══════════════════════════════════════════════════════════════════════════════

User Code
    │
    ▼
torch.export.export(model, inputs)
    │
    ├─→ Symbolic Tracing (FakeTensors)
    │   ├─→ Record operation sequence
    │   ├─→ Record parameter values (weights, biases)
    │   ├─→ Record tensor shapes
    │   └─→ Record module hierarchy (nn_module_stack)
    │
    ▼
ExportedProgram
    │
    ├─→ graph_module (torch.fx.GraphModule)
    │   └─→ graph (torch.fx.Graph)
    │       └─→ nodes (torch.fx.Node list)
    │           ├─→ name: node identifier
    │           ├─→ op: operation type (call_function, placeholder, output)
    │           ├─→ target: operation target (aten.conv2d.default)
    │           ├─→ args: positional arguments
    │           ├─→ kwargs: keyword arguments
    │           ├─→ all_input_nodes: input node list
    │           └─→ meta: metadata
    │               ├─→ nn_module_stack: module hierarchy
    │               └─→ val: symbolic value (FakeTensor)
    │
    ├─→ example_inputs: example inputs (for tracing only)
    ├─→ graph_signature: graph signature
    │   ├─→ input_specs: input specifications
    │   ├─→ parameters: parameter list
    │   └─→ buffers: buffer list
    │
    └─→ state_dict: parameter values dictionary
    │
    ▼
Model Explorer Adapter (Read-Only, Zero Execution)
    │
    ├─→ create_graph(): iterate over nodes
    │   ├─→ get_label(): read operation name
    │   ├─→ get_hierarchy(): read module hierarchy
    │   ├─→ add_incoming_edges(): read topology
    │   ├─→ add_node_attrs(): read parameter values
    │   └─→ add_outputs_metadata(): read shape and dtype
    │
    ▼
ModelExplorerGraphs (JSON format)
    │
    ▼
Angular UI (WebGL rendering)


═══════════════════════════════════════════════════════════════════════════════
                    KEY DIFFERENCES: TRACING vs EXECUTION vs READING
═══════════════════════════════════════════════════════════════════════════════

┌────────────────────┬─────────────────────┬─────────────────────┬─────────────────────┐
│ Aspect             │ Traditional         │ Symbolic Tracing    │ Model Explorer      │
│                    │ Inference           │ (torch.export)      │ Adapter             │
│                    │ model(x)            │                     │                     │
├────────────────────┼─────────────────────┼─────────────────────┼─────────────────────┤
│ Execute Computation│ ✓ Yes               │ ✗ No (FakeTensors)  │ ✗ No                │
│ Allocate Memory    │ ✓ Yes               │ ✗ No                │ ✗ No                │
│ Need GPU           │ ✓ Possibly          │ ✗ No                │ ✗ No                │
│ Need Example Inputs│ ✓ Yes               │ ✓ Yes               │ ✗ No                │
│ Record Graph       │ ✗ No                │ ✓ Yes               │ ✓ Read Only         │
│ Record Params      │ ✓ Runtime Values    │ ✓ Export-time Saved │ ✓ Read Only         │
│ Record Shapes      │ ✓ Dynamic           │ ✓ Static            │ ✓ Read Only         │
└────────────────────┴─────────────────────┴─────────────────────┴─────────────────────┘


═══════════════════════════════════════════════════════════════════════════════
                    NODE INFORMATION EXTRACTION (ALL STATIC READS)
═══════════════════════════════════════════════════════════════════════════════

For each torch.fx.Node, the Adapter extracts:

a) Node Label (Operation Name)
   ├─ If target has overloadpacket: str(fx_node.target.overloadpacket)
   │  Example: "aten.conv2d.default"
   ├─ If builtin function (getitem): "getitem"
   └─ Otherwise: str(fx_node.target)
      Example: "linear", "relu"

b) Hierarchy (from nn_module_stack)
   ├─ Placeholder nodes → "inputs" namespace
   └─ Other nodes → build from fx_node.meta['nn_module_stack']
      Example: "MobileNetV2/features/Conv2d_0"

c) Incoming Edges (Topology)
   └─ Iterate over fx_node.all_input_nodes
      Build: sourceNodeId, sourceNodeOutputId, targetNodeInputId

d) Node Attributes (Parameter Values)
   ├─ If target has _schema (ATen op):
   │  Extract args/kwargs from schema
   └─ If placeholder (input node):
      Look up inputs_map for tensor values

e) Output Metadata (Shape and Type)
   └─ Read fx_node.meta['val'] (FakeTensor)
      Extract dtype and shape
      Example: "torch.float32[1, 3, 224, 224]"


═══════════════════════════════════════════════════════════════════════════════
                    EXPORTEDPROGRAM FIELDS USED
═══════════════════════════════════════════════════════════════════════════════

┌─────────────────────────────────┬─────────────────────────────────────────┐
│ Field                           │ Usage                                   │
├─────────────────────────────────┼─────────────────────────────────────────┤
│ ep.graph_module                 │ torch.fx.GraphModule (primary source)   │
│ ep.graph_module.graph           │ torch.fx.Graph (node sequence)          │
│ ep.example_inputs               │ For inputs_map (display tensor values)  │
│ ep.graph_signature.input_specs  │ Map placeholder nodes to targets/values │
│ ep.graph_signature.parameters   │ Parameter names (legacy path)           │
│ ep.graph_signature.buffers      │ Buffer names (legacy path)              │
│ ep.state_dict                   │ Parameter values (legacy path)          │
│ ep._graph_module_flat_inputs    │ Flatten inputs (preferred over legacy)  │
└─────────────────────────────────┴─────────────────────────────────────────┘

FX Node Metadata Used:
┌─────────────────────────────────┬─────────────────────────────────────────┐
│ Key                             │ Usage                                   │
├─────────────────────────────────┼─────────────────────────────────────────┤
│ fx_node.meta['nn_module_stack'] │ Module hierarchy for visualization      │
│ fx_node.meta['val']             │ Symbolic tensor (dtype, shape)          │
└─────────────────────────────────┴─────────────────────────────────────────┘


═══════════════════════════════════════════════════════════════════════════════
                    WHY THIS DESIGN?
═══════════════════════════════════════════════════════════════════════════════

Advantages:
├─ Security: No execution of user code (avoids potential security risks)
├─ Performance: Only reads static graph (fast conversion)
├─ Determinism: Graph structure fixed at export time (no input-dependent changes)
└─ Lightweight: No GPU or large memory required

Trade-offs:
├─ Requires pre-exported model (torch.export.export())
├─ Cannot show runtime dynamic info (e.g., actual activation values)
└─ Some dynamic shapes may not be fully represented


═══════════════════════════════════════════════════════════════════════════════
                    USAGE EXAMPLE
═══════════════════════════════════════════════════════════════════════════════

import torch
import torchvision
import model_explorer

# 1. Load model
model = torchvision.models.mobilenet_v2().eval()

# 2. Export model (requires example inputs, performs symbolic tracing)
example_inputs = (torch.randn(1, 3, 224, 224),)
exported_program = torch.export.export(model, example_inputs)

# 3. Visualize (zero execution, only reads graph structure)
model_explorer.visualize_pytorch('mobilenet_v2', exported_program)


═══════════════════════════════════════════════════════════════════════════════
                    FILE LOCATIONS
═══════════════════════════════════════════════════════════════════════════════

┌─────────────────────────────────────────────────────────────────────────────┐
│ File                                                                        │
├─────────────────────────────────────────────────────────────────────────────┤
│ src/server/package/src/model_explorer/                                      │
│   builtin_pytorch_exportedprogram_adapter.py  (thin wrapper)                │
│   pytorch_exported_program_adater_impl.py     (core implementation)         │
│   config.py                                   (add_model_from_pytorch)      │
│   apis.py                                     (visualize_pytorch API)       │
└─────────────────────────────────────────────────────────────────────────────┘


## Key Classes & Data Models

### Extension Hierarchy

```
Extension (metaclass=ExtensionClassProcessor)
  ├── Adapter → type='adapter'
  │   ├── convert(model_path: str, settings: dict) → ModelExplorerGraphs
  │   └── metadata: AdapterMetadata (+fileExts: list[str])
  │
  └── NodeDataProvider → type='node_data_provider'
      ├── get_config_editors(provider_id: str) → GetConfigEditorsResult
      ├── run(provider_id, model_path, graph_id, config_values, graph)
      │     → NodeDataProviderResult
      └── metadata: NodeDataProviderMetadata (+icon, +filter)
```

### Graph Data Model (Python `graph_builder.py`)

```python
Graph
├── id: str
├── nodes: list[GraphNode]
├── groupNodeAttributes: GroupNodeAttributes  # namespace → {key: value}
├── groupNodeConfigs: list[GroupNodeConfig]    # namespaceRegex → layoutDirection
├── nodeLabelsToHide: list[str]
├── tasksData: TasksData                       # EdgeOverlaysData[]
└── layoutConfigs: LayoutConfigs               # nodeSep, rankSep, edgeSep

GraphNode
├── id: str
├── label: str                                  # display label
├── namespace: str                              # "layer1/layer2" (NO label at end!)
├── subgraphIds: list[str]                      # cross-graph navigation
├── attrs: list[KeyValue]                       # shown in info panel
├── incomingEdges: list[IncomingEdge]            # sourceNodeId, sourceNodeOutputId, targetNodeInputId
├── outputsMetadata: list[MetadataItem]         # per-output tensor metadata
├── inputsMetadata: list[MetadataItem]           # per-input tensor metadata + quantization
├── style: GraphNodeStyle | None                # backgroundColor, borderColor, hoveredBorderColor
└── config: GraphNodeConfig | None              # pinToGroupTop

EdgeOverlay
├── name: str
├── edgeColor: str                               # render color when selected
├── edges: list[Edge]                            # sourceNodeId, targetNodeId, label
├── edgeWidth: int (default=2)
├── edgeLabelFontSize: float (default=7.5)
└── showEdgesConnectedToSelectedNodeOnly: bool?
```

### Node Data Models

```python
# Python (node_data_builder.py)
ModelNodeData → graphIdToGraphNodeData: dict[str, GraphNodeData]
GraphNodeData → nodeKeyToNodeDataResult: dict[str, NodeDataResult]
                 thresholds: dict, gradient: dict, displayOptions: dict
NodeDataResult → value: float, bgColor?: str, textColor?: str
```

## Extension Communication Protocol

```
Frontend                            Backend
────────                             ───────

  ExtensionService                   Flask Server
  .sendCommandToExtension(cmd)
         │                                │
         │  GET /api/v1/send_command      │  (Colab)
         │  ?json={cmd}                   │
         │  ─────────────────────────►    │
         │                                │  ExtensionManager.run_cmd(cmd)
         │  POST /apipost/v1/send_command │  (Standard)
         │  body: JSON.stringify(cmd)     │
         │  ─────────────────────────►    │
         │                                ├── Find extension by ID
         │                                ├── Adapter: AdapterRunner
         │                                │   .run_adapter(ext, cmd)
         │                                │   → ModelExplorerGraphs
         │                                └── NDP: NdpRunner
         │                                    .run_ndp(ext, cmd)
         │                                    → NodeDataProviderResult
         │                                │
         │  ◄─────────────────────────    │
         │  {graphs: [...], error?: ...}  │

  Command types:
    AdapterConvertCommand {
      cmdId: 'convert',
      extensionId: str,
      modelPath: str,
      settings: dict,
      deleteAfterConversion: bool
    }

    NdpRunCommand {
      cmdId: 'run',
      extensionId: str,
      modelPath: str,
      graphId: str,
      configValues: dict,
      graph?: Graph  // not sent in internal colab
    }

    NdpGetConfigEditorsCommand {
      cmdId: 'get_config_editors',
      extensionId: str
    }
```

## Theme System

CSS custom properties from `theme/colors.scss` — two mixins: `light-colors`, `dark-colors`:

| Element | Light | Dark |
|---------|-------|------|
| Primary accent | `#0b57d0` | `#a8c7fa` |
| Surface bg | `#fff` → `#f0f4f9` (5 levels) | `#131314` → `#1e1f20` |
| Text primary | `#1f1f1f` | `#e3e3e3` |
| Default edge | `#aaa` | `#666` |
| Dimmed edge | `#eaeaea` | `#1f1f1f` |
| Incoming edge (green) | `#009e73` | `#5bb974` |
| Outgoing edge (orange) | `#d55e00` | `#e58344` |
| Search highlight | `#f5d55a` | `#77610c` |
| Identical group | `#e2edff` | `#34659d` |
| Artificial group | `#800080` | `#a24e99` |
| Group bg (6 shades) | `#f0f4f8`→`#c5d5e6` | `#152231`→`#27405c` |
| Active panel | `#ea8600` | `#f8cd77` |
| Tooltip | `rgba(0,0,0,0.9)` | `rgba(255,255,255,0.9)` |

## REST API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/v1/get_extensions` | GET | List all adapter + NDP metadata |
| `/api/v1/send_command` | GET | Execute command (Colab, params via `?json=...`) |
| `/apipost/v1/send_command` | POST | Execute command (standard, JSON body) |
| `/apipost/v1/upload` | POST | Upload model file → `{path: '/tmp/...'}` |
| `/api/v1/load_graphs_json?graph_index=N` | GET | Load pre-converted graph |
| `/api/v1/load_node_data?node_data_index=N` | GET | Load node data JSON |
| `/api/v1/read_text_file?path=PATH` | GET | Read text file from disk |
| `/api/v1/check_new_version` | GET | Check PyPI for newer version |
| `/api/v1/notify_user_provided_model_path?path=PATH` | GET | Register file for `--watch` |
| `/apipost/v1/update_config` | POST | Update config (reuse mode) → SSE broadcast |
| `/apipost/v1/refresh_page` | POST | Force UI refresh via SSE |
| `/apistream/server_director` | GET | SSE stream (text/event-stream) |
| `/check_health` | GET | → `model_explorer_ok` |
| `/` | GET | Serve `index.html` |
| `/<path>` | GET | Serve static files from `web_app/` |

## Visualizer Base Class API

`ModelGraphVisualizerBase` (`model_graph_visualizer_base.ts`, 834 lines):

**Inputs**: `graphCollections` (required), `config`, `initialUiState`, `benchmark`, `theme`, `nodeDataSources`, `onPortal`

**Outputs**: `titleClicked`, `uiStateChanged`, `modelGraphProcessed`, `remoteNodeDataPathsChanged`, `syncNavigationModeChanged`, `selectedNodeChanged`, `hoveredNodeChanged`, `doubleClickedNodeChanged`, `nodeSearchTriggered`, `nodeStylerOpened`

**Public Methods**: `selectNode(id, graphId, collectionLabel?, paneIndex?)`, `addNodeDataProviderData(...)`, `addNodeAttributes(...)`, `expandAllLayers(paneIndex?)`, `collapseAllLayers(paneIndex?)`, `collapseInfoPanel(paneIndex?)`, `showInfoPanel(paneIndex?)`, `setViewOnEdge(mode, paneIndex?, value?)`, `replaceGraph(graph)`, `setProcessing(msg)`, `setVisualizerConfig(config)`, `forceRerenderGraphs()`

## Frontend Services Reference

| Service | Location | Role |
|---------|----------|------|
| `ExtensionService` | `services/` | HTTP communication with backend for extension metadata + commands |
| `AdapterExtensionService` | `services/` | Registers adapters by file extension, dedup by id |
| `ModelLoaderService` | `services/` | Upload → convert → parse pipeline |
| `ServerDirectorService` | `services/` | SSE client (EventSource), listens for directives |
| `SettingsService` | `services/` | Settings form + localStorage persistence |
| `ThemeService` | `services/` | Theme toggle (light/dark) |
| `UrlService` | `services/` | URL parameter encode/decode |
| `GaService` | `services/` | Google Analytics events |
| `I18nService` | `services/` | Internationalization |
| `AppService` | `visualizer/` | **Central state**: graph collections, panes, selection, theme, config |
| `UiStateService` | `visualizer/` | UI state persistence (selected node, expanded layers) |
| `WorkerService` | `visualizer/` | Web Worker lifecycle + postMessage |
| `ThreejsService` | `visualizer/` | Three.js library async loading |
| `NodeStylerService` | `visualizer/` | Rule-based node coloring |
| `SyncNavigationService` | `visualizer/` | Multi-pane sync |
| `VisualizerThemeService` | `visualizer/` | CSS variable management |
| `NodeDataProviderExtensionService` | `visualizer/` | NDP run management + overlay |
| `InfoPanelService` | `visualizer/` | Info panel content builder |
| `EdgeOverlaysService` | `visualizer/` | Edge overlay state |
| `SubgraphSelectionService` | `visualizer/` | Subgraph export |
| `SplitPaneService` | `visualizer/` | Drag-to-resize split pane |
| `LocalStorageService` | `visualizer/` | localStorage wrapper |

## Development Guide

### Python Code Style

- **Indent**: 2 spaces, **Line width**: 80 chars
- Follow PyInk/Black formatting
- All files must have Apache 2.0 copyright header (checked by `ci/code_style_check.sh`)
- Run check: `bash ci/code_style_check.sh` (auto-downloads Pigweed tools)

### Building

```bash
# C++ adapter (Bazel + Python wheel)
cd src/builtin-adapter
bash python/pip_package/build_pip_package.sh 0.1.14
# Output: gen/adapter_pip/dist/*.whl (pybind11 shared lib + Python wrapper)

# Python server
cd src/server/package
pip install -e .
# Or: python -m build → dist/*.whl

# Angular UI
cd src/ui
npm install
npm start            # dev server (localhost:4200 → Flask proxy)
npm run build        # production → web_app/ static files
npm test             # Karma + Jasmine
npx tsc --noEmit     # type check

# NPM custom element
cd src/ui
bash scripts/build_npm.sh
# Output: custom_element_npm/ → publishable npm package
```

### CI/CD

- **formatting.yml**: Runs on all PRs → `code_style_check.sh`
- **build_single.yml**: Manual trigger → 1 OS × 1 Python version
- **build_all_adapters.yml**: Manual trigger → all platforms (tag: `adapter-v{version}`)

### Adding a Custom Adapter

```python
from model_explorer import Adapter, AdapterMetadata, Graph, GraphNode

class MyAdapter(Adapter):
    metadata = AdapterMetadata(
        id='my_adapter', name='My Adapter',
        description='Converts custom format',
        sourceRepo='https://github.com/...',
        fileExts=['.myformat']
    )
    def convert(self, model_path: str, settings: dict) -> ModelExplorerGraphs:
        node = GraphNode(id='n0', label='MyOp', namespace='layer1')
        return {'graphs': [Graph(id='g0', nodes=[node])]}

# Auto-registered on class definition via metaclass.
# Usage: model-explorer --extensions my_adapter model.myformat
```

## Quick File Lookup

| Purpose | File |
|---------|------|
| Server entry | `src/server/package/src/model_explorer/server.py` |
| CLI entry | `src/server/package/src/model_explorer/cmdline.py` |
| Public API exports | `src/server/package/src/model_explorer/__init__.py` |
| Python API functions | `src/server/package/src/model_explorer/apis.py` |
| Config class | `src/server/package/src/model_explorer/config.py` |
| Extension manager | `src/server/package/src/model_explorer/extension_manager.py` |
| Extension metaclass | `src/server/package/src/model_explorer/extension_class_processor.py` |
| Adapter base | `src/server/package/src/model_explorer/adapter.py` |
| NDP base | `src/server/package/src/model_explorer/node_data_provider.py` |
| Graph data models | `src/server/package/src/model_explorer/graph_builder.py` |
| PyTorch converter | `src/server/package/src/model_explorer/pytorch_exported_program_adater_impl.py` |
| C++ MLIR converter | `src/builtin-adapter/model_json_graph_convert.cc` |
| C++ direct TFLite | `src/builtin-adapter/direct_flatbuffer_to_json_graph_convert.cc` |
| C++ direct SavedModel | `src/builtin-adapter/direct_saved_model_to_json_graph_convert.cc` |
| C++ HLO adapter | `src/builtin-adapter/hlo_adapter/direct_hlo_to_json_graph_convert.cc` |
| C++ graph builder | `src/builtin-adapter/graphnode_builder.h` |
| C++ translation | `src/builtin-adapter/translate_helpers.cc` |
| C++ schema structs | `src/builtin-adapter/formats/schema_structs.h` |
| C++ CLI | `src/builtin-adapter/models_to_json_main.cc` |
| Main visualizer | `src/ui/src/components/visualizer/model_graph_visualizer.ts` |
| Visualizer base | `src/ui/src/components/visualizer/model_graph_visualizer_base.ts` |
| WebGL renderer | `src/ui/src/components/visualizer/webgl_renderer.ts` |
| Three.js service | `src/ui/src/components/visualizer/webgl_renderer_threejs_service.ts` |
| Worker dispatcher | `src/ui/src/components/visualizer/worker/worker.ts` |
| Graph processor | `src/ui/src/components/visualizer/worker/graph_processor.ts` |
| Graph layout (dagre) | `src/ui/src/components/visualizer/worker/graph_layout.ts` |
| Graph expander | `src/ui/src/components/visualizer/worker/graph_expander.ts` |
| Input graph types | `src/ui/src/components/visualizer/common/input_graph.ts` |
| ModelGraph types | `src/ui/src/components/visualizer/common/model_graph.ts` |
| Visualizer config | `src/ui/src/components/visualizer/common/visualizer_config.ts` |
| Worker events | `src/ui/src/components/visualizer/common/worker_events.ts` |
| Home page | `src/ui/src/components/home_page/home_page.ts` |
| Model loader | `src/ui/src/services/model_loader_service.ts` |
| Extension service | `src/ui/src/services/extension_service.ts` |
| Built-in adapter defs | `src/ui/src/services/internal_adapter_extensions.ts` |
| Theme colors | `src/ui/src/theme/colors.scss` |
| Custom element | `src/ui/src/custom_element/custom_element.ts` |
| npm build script | `src/ui/scripts/build_npm.sh` |
| C++ build script | `src/builtin-adapter/python/pip_package/build_pip_package.sh` |
| CI style check | `ci/code_style_check.sh` |

## Troubleshooting

| Issue | Solution |
|-------|----------|
| Port in use | `--port=8081` or auto-scan (8080-8099 then random via portpicker) |
| Extension not found | Module must be importable; class must subclass `Adapter` or `NodeDataProvider` |
| Model not loading | Check file ext matches adapter's `fileExts` |
| C++ adapter missing | `pip install ai-edge-model-explorer-adapter`; not available on Windows |
| Workbench PyTorch fails without C++ | Only `builtin_pytorch_exportedprogram_adapter` loaded when C++ adapter absent |
| Worker errors | Ensure `worker_deps.js` in `public/static_files/` accessible |
| Custom element not rendering | Copy `worker.js` + `static_files/` to consumer's public dir |
| SSE not working | Ensure `/apistream/server_director` is accessible; check CORS headers |

## References

- [GitHub](https://github.com/google-ai-edge/model-explorer)
- [DeepWiki](https://deepwiki.com/google-ai-edge/model-explorer/)
- [PyPI](https://pypi.org/project/ai-edge-model-explorer/)
- [npm](https://www.npmjs.com/package/ai-edge-model-explorer-visualizer)
- [Hugging Face](https://huggingface.co/spaces/google/model-explorer)
- [Wiki: Installation](https://github.com/google-ai-edge/model-explorer/wiki/1.-Installation)
- [Wiki: User Guide](https://github.com/google-ai-edge/model-explorer/wiki/2.-User-Guide)
- [Wiki: Develop Adapter](https://github.com/google-ai-edge/model-explorer/wiki/6.-Develop-Adapter-Extension)
- [YouTube Intro](https://youtu.be/DgkLKybBVcs)
- [Blog](https://research.google/blog/model-explorer/)
- [ONNX Adapter](https://github.com/justinchuby/model-explorer-onnx)
- [VGF Adapter](https://github.com/arm/vgf-adapter-model-explorer)
- [TOSA Adapter](https://github.com/arm/tosa-adapter-model-explorer)
