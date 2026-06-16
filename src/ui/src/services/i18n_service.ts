/**
 * @license
 * Copyright 2024 The Model Explorer Authors. All Rights Reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 * ==============================================================================
 */

import {Injectable, Pipe, PipeTransform, inject, signal, WritableSignal} from '@angular/core';

import {LOCAL_STORAGE_SERVICE_INJECTION_TOKEN} from '../common/local_storage_service_interface';

export type Locale = 'en' | 'zh';

const LANGUAGE_STORAGE_KEY = 'model_explorer_language';

const TRANSLATIONS: Record<Locale, Record<string, string>> = {
  en: {},
  zh: {
    // === General ===
    'Advanced settings': '高级设置',
    'Settings are stored in current browser\'s local storage': '设置保存在当前浏览器的本地存储中',
    'Close': '关闭',
    'Reset to default': '恢复默认',
    'Model Explorer': 'Model Explorer',
    'GitHub': 'GitHub',
    'File issue or feature request': '提交问题或功能请求',
    'About': '关于',
    'Open source libraries': '开源库',
    'Dismiss': '关闭',
    'Switch theme': '切换主题',
    'Drop to add model files': '拖放以添加模型文件',
    'Absolute file paths (recommended for large models)': '绝对文件路径（推荐用于大型模型）',
    'The Google Terms of Service apply to your use of this offering': '您的使用受 Google 服务条款约束',
    'Loading...': '加载中...',

    // === Welcome card ===
    'Welcome to Model Explorer': '欢迎使用 Model Explorer',
    'A modern model graph visualizer and debugger': '现代化的模型图可视化与调试工具',
    'Learn more from GitHub': '从 GitHub 了解更多',

    // === Model source input ===
    'Select Models': '选择模型',
    'Select models from your comupter or enter the file paths directly (up to 10 in total).': '从电脑中选择模型或直接输入文件路径（最多10个）。',
    'Built-in model formats:': '内置模型格式：',
    'Loaded custom extensions:': '已加载的自定义扩展：',
    'Add': '添加',
    'or': '或',
    'Select from your computer': '从电脑中选择',
    'You have selected maximum number of models': '已达到最大模型数量',
    'Model name': '模型名称',
    'Status': '状态',
    'Adapter': '适配器',
    'Delete': '删除',
    'Unsupported model format': '不支持的模型格式',
    'selected': '已选择',
    'View selected models': '查看选中的模型',
    'Support TF, TFL, StableHLO, Shardy, and TOSA dialect.': '支持 TF、TFL、StableHLO、Shardy 和 TOSA 方言。',
    'Adapters transform model files into an intermediate format that Model Explorer can understand and visualize. For certain model types, multiple adapters may exist, offering different transformation approaches. The "default" adapter should cover the majority of common scenarios.': '适配器将模型文件转换为 Model Explorer 可以理解和可视化的中间格式。对于某些模型类型，可能存在多个适配器，提供不同的转换方式。"默认"适配器应覆盖大多数常见场景。',
    'You can also create your own adapter extensions to add support for more model formats.': '您也可以创建自己的适配器扩展来支持更多模型格式。',
    'Default': '默认',

    // === Settings service labels ===
    'Maximum element count for constant tensor values': '常量张量值的最大元素数量',
    'Controls the number of values extracted from the constant tensors during model processing. Increasing this number may impact performance due to larger payload sizes.': '控制模型处理过程中从常量张量提取的值数量。增加此数量可能因更大的有效负载大小而影响性能。',
    'Show welcome card': '显示欢迎卡片',
    'Hide op nodes with labels below (comma separated)': '隐藏以下标签的操作节点（逗号分隔）',
    'Removes op nodes from model graphs if their label matches any of the labels entered below.': '如果操作节点的标签与下方输入的任何标签匹配，则从模型图中移除该节点。',
    'Maximum number of nodes in an artificial layer': '人工层中的最大节点数',
    'Controls the maximum number of immediate child nodes displayed under a layer. When the number of child nodes exceeds this limit, Model Explorer automatically groups them into smaller, more manageable artificial layers to improve layout performance and readability.': '控制层下显示的直接子节点最大数量。当子节点数量超过此限制时，Model Explorer 会自动将它们分组为更小、更易管理的人工层，以提高布局性能和可读性。',
    'Op node label font size': '操作节点标签字体大小',
    'Layer node label font size': '层节点标签字体大小',
    'Edge label font size': '边标签字体大小',
    'Info panel font size': '信息面板字体大小',
    'Maximum number of characters to display for an edge label': '边标签显示的最大字符数',
    'Edge color (light mode)': '边颜色（浅色模式）',
    'Edge color (dark mode)': '边颜色（深色模式）',
    'Op node bg color (light mode)': '操作节点背景色（浅色模式）',
    'Op node bg color (dark mode)': '操作节点背景色（深色模式）',
    'Disallow vertical edge labels': '禁止垂直边标签',
    'When View tensor shape on edge is turned on, Model Explorer will try to position the shape along the edge curve. When the edge is close to vertical, the shape may be hard to read. Enabling this option will force the shapes to be rendered horizontally in such situations to improve readability.':
      '当"在边上查看张量形状"开启时，Model Explorer 会尝试沿边曲线定位形状。当边接近垂直时，形状可能难以阅读。启用此选项将强制在这些情况下水平渲染形状以提高可读性。',
    'Keep layers with a single op node child': '保留只有单个操作节点子节点的层',
    'By default, layers with a single op node as its child are automatically removed to improve graph readability. Turn this toggle on to keep those layers.':
      '默认情况下，只有一个操作节点作为子节点的层会被自动移除以提高图的可读性。打开此开关以保留这些层。',
    'Show op node out-of-layer edges without selecting': '无需选中即可显示操作节点的跨层边',
    'By default, an op node\'s edges that go out of the layer is only visible when the op node is selected. Turn this toggle on to see those edges without needing to select the node. ⚠️ This feature will make the model graph look more noisy and harder to read especially for larger models.':
      '默认情况下，操作节点的跨层边仅在选中该节点时可见。打开此开关无需选中节点即可查看这些边。⚠️ 此功能会使模型图看起来更嘈杂，尤其对于大型模型更难阅读。',
    'Highlight inputs and outputs of the selected layer node': '高亮选中层节点的输入和输出',
    'By default, inputs and outputs are highlighted only when an op node is selected. Enable this setting to see inputs and outputs for a selected layer node, including all its descendant op nodes within that layer.':
      '默认情况下，仅在选中操作节点时才高亮显示输入和输出。启用此设置可查看选中层节点的输入和输出，包括该层内所有后代操作节点。',
    'Hide node data entries with empty values': '隐藏值为空的节点数据条目',
    'Enable this setting to hide node data entries (on node overlay and in side panel) with empty values.':
      '启用此设置可隐藏值为空的节点数据条目（在节点叠加层和侧面板中）。',
    'Show side panel only when a node is selected': '仅在选中节点时显示侧面板',
    'Use SVG text renderer': '使用 SVG 文本渲染器',
    'Enable this to render node label and on-node attribute texts using SVG for improved clarity, especially at smaller font sizes. It also supports rendering non-ASCII characters. ⚠️ Note: This may impact performance when rendering large models.':
      '启用此选项可使用 SVG 渲染节点标签和节点属性文本以提高清晰度，尤其是在较小的字体大小下。它还支持渲染非 ASCII 字符。⚠️ 注意：渲染大型模型时可能影响性能。',

    // === Title bar ===
    'Back home': '返回首页',

    // === Search bar ===
    'Search nodes/layers by regex': '通过正则表达式搜索节点/层',
    'No matching results': '没有匹配结果',
    'Click to locate node. Alt+Click to locate and select node.': '点击定位节点。Alt+点击定位并选中节点。',
    'Use regex(es) to match nodes by label, attributes, input/output node label, and input/output metadata. Regexes separated by spaces are combined using the logical AND.':
      '使用正则表达式匹配节点的标签、属性、输入/输出节点标签和输入/输出元数据。以空格分隔的正则表达式使用逻辑与组合。',
    'For attributes and I/O metadata, regex will try to match': '对于属性和 I/O 元数据，正则表达式将尝试匹配',

    // === Selection panel ===
    'Selection': '选择',
    'Clear': '清除',
    'Download subgraph': '下载子图',
    'Export to resource': '导出到资源',

    // === Info panel ===
    'Graph info': '图信息',
    'Node info': '节点信息',
    'Layer info': '层信息',
    'Layer attributes': '层属性',
    'Attributes': '属性',
    'Node data providers': '节点数据提供者',
    'Identical groups': '相同组',
    'inputs': '输入',
    'outputs': '输出',
    'layer inputs': '层输入',
    'layer outputs': '层输出',
    'Identical layers': '相同层',
    'Namespace hierarchy': '命名空间层级',
    'Click to hide highlight': '点击隐藏高亮',
    'Click to show highlight': '点击显示高亮',
    'Click: locate\nAlt+click: select': '点击：定位\nAlt+点击：选择',
    'Show info panel': '显示信息面板',
    'Hide info panel': '隐藏信息面板',
    'op node count': '算子节点数',
    'layer count': '层数',
    'op name': '算子名称',
    'id': 'ID',
    'namespace': '命名空间',
    'name': '名称',
    '#children': '子节点数',
    '#descendants': '后代数',
    'connects to': '连接到',
    'values': '值',
    'output': '输出',

    // === Graph selector panel ===
    'Filter graphs': '筛选图',
    'Open in split pane': '在分屏中打开',
    'nodes': '个节点',
    'node': '个节点',
    'result': '个结果',
    'results': '个结果',
    'Download processed graphs json': '下载处理后的图 JSON',
    'Select an option': '选择一个选项',

    // === Search bar ===
    'Label': '标签',
    'Attrs': '属性',
    'Inputs': '输入',
    'Outputs': '输出',

    // === Legends panel ===
    'Artificial layer to reduce layout load': '用于减少布局负载的人工层',
    '(if any)': '（如果有）',
    'Zoom': '缩放',
    'Ctrl+Scroll': 'Ctrl+滚轮',
    'Pan': '平移',
    'Drag or scroll': '拖拽或滚动',
    'Op': '算子',
    'Layer': '层',
    'Selected': '已选中',
    'Identical': '相同',

    // === View on node ===
    'Op node id': '算子节点ID',
    'Op node attributes': '算子节点属性',
    'Op node inputs': '算子节点输入',
    'Op node outputs': '算子节点输出',
    'Layer node children count': '层节点子节点数',
    'Layer node descendants count': '层节点后代数',
    'Layer node attributes': '层节点属性',
    'Off': '关闭',
    'Tensor shape': '张量形状',
    'Output metadata': '输出元数据',
    'Input metadata': '输入元数据',
    'Source node attribute': '源节点属性',
    'Target node attribute': '目标节点属性',
    'Metadata key': '元数据键',
    'Attribute key': '属性键',

    // === Complex queries ===
    'Match label': '匹配标签',
    'Match attributes': '匹配属性',
    'Match inputs (op node only)': '匹配输入（仅算子节点）',
    'Match outputs (op node only)': '匹配输出（仅算子节点）',
    'Op nodes only': '仅算子节点',
    'Layer nodes only': '仅层节点',
    'Op and layer nodes': '算子和层节点',
    'Regex': '正则表达式',
    'Attribute value range': '属性值范围',

    // === Node styler ===
    'Style nodes with custom rules': '使用自定义规则设置节点样式',
    'Node styler': '节点样式器',
    'Use the buttons below to apply styling rules to this graph': '使用下方按钮为此图应用样式规则',
    'Queries to match nodes': '匹配节点的查询',
    'Styles to apply': '要应用的样式',
    'Rules use your defined queries to match nodes for styling. All queries within a rule are connected with AND logic.':
      '规则使用您定义的查询来匹配需要样式的节点。规则内的所有查询通过 AND 逻辑连接。',
    'Left pane': '左面板',
    'Right pane': '右面板',
    'Move up': '上移',
    'Move down': '下移',
    'Duplicate rule': '复制规则',
    'Delete rule': '删除规则',
    'No rules configured. Click the "Add rule" button below to get started.': '未配置规则。点击下方"添加规则"按钮开始。',
    'Add rule': '添加规则',
    'Import rules': '导入规则',
    'Export rules': '导出规则',
    'Done': '完成',

    // === Snapshot manager ===
    'Maximum state count reached': '已达到最大状态数',
    'Save the current graph state': '保存当前图状态',
    'The saved state can be restored by clicking the corresponding state number. You can save up to 9 states.':
      '点击对应的状态编号即可恢复已保存的状态。最多可保存9个状态。',
    'Shortcut key:': '快捷键：',

    // === Model graph visualizer ===
    'No graphs': '没有图',

    // === Benchmark runner ===
    'Model Explorer Benchmark Test': 'Model Explorer 基准测试',
    'Node count': '节点数量',
    'Edge count': '边数量',
    'Colorize': '着色',
    'Start': '开始',
    'Generating graph. Please wait...': '正在生成图，请稍候...',

    // === Complex queries ===
    'Attr name': '属性名',
    'min': '最小值',
    'max': '最大值',
    'Node type': '节点类型',
    'Delete query': '删除查询',
    'Add query': '添加查询',

    // === Edge overlays dropdown ===
    'Show custom edge overlays on graph': '在图上显示自定义边叠加层',
    'Edge overlays': '边叠加层',
    'Guide': '指南',
    'No loaded edge overlays': '没有已加载的边叠加层',
    'View': '查看',
    'Only show edges connected to selected node': '仅显示与选中节点相连的边',
    'Maximum hops:': '最大跳数：',
    'Load from computer': '从电脑加载',
    'Upload': '上传',

    // === Expandable info text ===
    'Showing at most': '最多显示',
    'elements': '个元素',
    'all elements': '所有元素',
    'configurable in Settings in homepage': '可在首页设置中配置',

    // === NDP extensions panel ===
    'No extensions': '没有扩展',

    // === Node data provider dropdown ===
    'Style nodes with custom data': '使用自定义数据设置节点样式',
    'Add per-node data': '添加逐节点数据',
    'Load json data file': '加载 JSON 数据文件',
    'From computer': '从电脑',
    'Extensions': '扩展',

    // === Run NDP extension dialog ===
    'Run:': '运行：',
    '(required)': '（必填）',
    'Drag and drop file here or': '拖放文件到此处或',
    'Choose file': '选择文件',
    'Accepts:': '接受格式：',
    'Uploading': '正在上传',
    'Remove': '移除',
    'Reset': '重置',
    'Cancel': '取消',
    'Run': '运行',

    // === View on node ===
    'Select data to view on nodes / edges': '选择要在节点/边上显示的数据',
    'View on nodes': '在节点上显示',
    'View on edges': '在边上显示',
    'Filter by regex': '按正则表达式筛选',
    'Use regex to match': '使用正则表达式匹配',

    // === Sync navigation ===
    'Sync': '同步',
    'Synchronize the node selection across two panes by the given node id mapping.': '通过给定的节点 ID 映射同步两个面板中的节点选择。',
    'Select a sync mode': '选择同步模式',
    'Highlight deleted and new nodes': '高亮删除和新增的节点',
    'Disabled': '已禁用',
    'Match node id': '匹配节点ID',
    'Upload mapping from computer': '从电脑上传映射',
    'Load mapping from CNS': '从CNS加载映射',
    'From Visualizer Config': '从可视化器配置',

    // === New version chip ===
    'New version available': '有新版本可用',
    'Model Explorer v{version} is available. You are running v{runningVersion}.' : 'Model Explorer v{version} 已可用。您正在运行 v{runningVersion}。',
    'Run the following command in your console to upgrade:': '在控制台运行以下命令进行升级：',
    'Release notes': '发布说明',
    'Download desktop app': '下载桌面应用',

    // === Model source input ===
    'Processing': '处理中',
    '<Graphs imported from server>': '<从服务器导入的图>',

    // === Split panes container ===
    'Processing graph...': '正在处理图...',
    'Please remain on this page while the model is being processed': '模型处理期间请保持在当前页面',
    'Swap pane': '交换面板',
    'Close pane': '关闭面板',
    'No mapped node found': '未找到映射节点',
    'Processing nodes and edges': '正在处理节点和边',
    'Processing layer namespaces': '正在处理层命名空间',
    'Processing layout data': '正在处理布局数据',
    'Splitting large layers (if any)': '正在分割大层（如有）',
    'Laying out root layer': '正在布局根层',
    'Finding identical layers': '正在查找相同层',

    // === Display language ===
    'Switch language': '切换语言',
    'Switch the interface display language between English and Chinese.': '在英文和中文之间切换界面显示语言。',

    // === Renderer wrapper ===
    'Zoom to fit': '缩放以适应',
    'Shortcut: SPACE': '快捷键：空格',
    'Expand all layers in the graph': '展开图中所有层',
    'Collapse all layers in the graph': '折叠图中所有层',
    'Flatten all layers in the graph': '展平图中所有层',
    'Nodes will be laid out without any layers data': '节点将在没有层数据的情况下布局',
    'Enable inputs/outputs tracing': '启用输入/输出追踪',
    'Disable inputs/outputs tracing': '禁用输入/输出追踪',
    'Highlight selected node\'s ancestors and descendants and dim the rest': '高亮选中节点的祖先和后代，并淡化其余部分',
    'Download graph as PNG': '下载图为 PNG',
    'The maximum PNG size is limited to 5000 x 5000': 'PNG 最大尺寸限制为 5000 x 5000',
    'Graph in current viewport': '当前视口中的图',
    'Full graph': '完整图',
    'Transparent background': '透明背景',

    // === WebGL renderer ===
    'Expand layer & all sub-layers': '展开层及所有子层',
    'Collapse layer & all sub-layers': '折叠层及所有子层',
    'Open layer in popup': '在弹窗中打开层',
    'Download layer\'s JSON graph': '下载层的 JSON 图',
    'Alt-click to open in split pane': 'Alt+点击在分屏中打开',

    // === Theme menu ===
    'Light mode': '浅色模式',
    'Dark mode': '深色模式',

    // === Node data provider summary panel ===
    'regex to filter nodes': '正则表达式筛选节点',
  },
};

@Injectable({providedIn: 'root'})
export class I18nService {
  private readonly localStorageService = inject(
    LOCAL_STORAGE_SERVICE_INJECTION_TOKEN,
  );

  readonly locale: WritableSignal<Locale>;

  constructor() {
    const saved =
      this.localStorageService.getItem(LANGUAGE_STORAGE_KEY) || 'en';
    this.locale = signal<Locale>(saved as Locale);
  }

  setLocale(locale: Locale) {
    this.locale.set(locale);
    this.localStorageService.setItem(LANGUAGE_STORAGE_KEY, locale);
  }

  toggleLocale() {
    const next = this.locale() === 'en' ? 'zh' : 'en';
    this.setLocale(next);
  }

  translate(key: string): string {
    const loc = this.locale();
    if (loc === 'en') {
      return key;
    }
    return TRANSLATIONS.zh[key] || key;
  }
}

/**
 * Pipe for translating keys in templates.
 * Usage: {{ 'key' | i18n }}
 */
@Pipe({
  name: 'i18n',
  standalone: true,
  pure: false,
})
export class I18nPipe implements PipeTransform {
  private readonly i18nService = inject(I18nService);

  transform(key: string): string {
    // Access locale signal to make pipe re-evaluate on language change.
    this.i18nService.locale();
    return this.i18nService.translate(key);
  }
}
