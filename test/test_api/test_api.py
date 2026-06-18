#!/usr/bin/env python3
"""Test script for Model Explorer Flask API endpoints.

Usage:
  # Start the server first (in another terminal):
  python logs/123.py --mode view logs/output.json

  # Then run tests:
  python logs/api_test.py
  python logs/api_test.py --host 127.0.0.1 --port 8080
"""

import argparse
import json
import os
import sys
import time

import requests


class ApiTest:
  """Test suite for Model Explorer Flask API."""

  def __init__(self, base_url: str):
    self.base_url = base_url.rstrip('/')
    self.passed = 0
    self.failed = 0
    self.errors = []

  def _url(self, path: str) -> str:
    return f'{self.base_url}{path}'

  def _test(self, name: str, func):
    """Run a test and record result."""
    try:
      func()
      self.passed += 1
      print(f'  ✓ {name}')
    except AssertionError as e:
      self.failed += 1
      self.errors.append((name, str(e)))
      print(f'  ✗ {name}: {e}')
    except requests.RequestException as e:
      self.failed += 1
      self.errors.append((name, f'Request error: {e}'))
      print(f'  ✗ {name}: Request error: {e}')
    except Exception as e:
      self.failed += 1
      self.errors.append((name, str(e)))
      print(f'  ✗ {name}: {e}')

  def test_check_health(self):
    """Test GET /check_health"""
    def check():
      resp = requests.get(self._url('/check_health'), timeout=5)
      assert resp.status_code == 200, f'Status: {resp.status_code}'
      assert resp.text == 'model_explorer_ok', f'Body: {resp.text}'
    self._test('GET /check_health', check)

  def test_get_extensions(self):
    """Test GET /api/v1/get_extensions"""
    def check():
      resp = requests.get(self._url('/api/v1/get_extensions'), timeout=5)
      assert resp.status_code == 200, f'Status: {resp.status_code}'
      data = resp.json()
      assert 'extensions' in data or isinstance(data, list), \
          f'Unexpected response: {data}'
    self._test('GET /api/v1/get_extensions', check)

  def test_index_html(self):
    """Test GET / (index.html)"""
    def check():
      resp = requests.get(self._url('/'), timeout=5)
      assert resp.status_code == 200, f'Status: {resp.status_code}'
      assert 'Model Explorer' in resp.text or 'app-root' in resp.text, \
          'Missing expected content'
    self._test('GET / (index.html)', check)

  def test_send_command_get(self):
    """Test GET /api/v1/send_command with get_extensions"""
    def check():
      cmd = json.dumps({
          'cmdId': 'get_extensions',
          'extensionId': 'builtin_pytorch_exportedprogram',
      })
      resp = requests.get(
          self._url('/api/v1/send_command'),
          params={'json': cmd},
          timeout=10,
      )
      # 200=success, 500=command failed (e.g. missing model) - both are valid
      assert resp.status_code in (200, 500), f'Status: {resp.status_code}'
    self._test('GET /api/v1/send_command (get_extensions)', check)

  def test_send_command_post(self):
    """Test POST /apipost/v1/send_command"""
    def check():
      cmd = {
          'cmdId': 'get_extensions',
          'extensionId': 'builtin_pytorch_exportedprogram',
      }
      resp = requests.post(
          self._url('/apipost/v1/send_command'),
          json=cmd,
          timeout=10,
      )
      assert resp.status_code in (200, 500), f'Status: {resp.status_code}'
    self._test('POST /apipost/v1/send_command (get_extensions)', check)

  def test_load_graphs_json(self):
    """Test GET /api/v1/load_graphs_json"""
    def check():
      resp = requests.get(
          self._url('/api/v1/load_graphs_json'),
          params={'graph_index': 0},
          timeout=5,
      )
      # May return 200 or 404 depending on whether graphs are loaded
      assert resp.status_code in (200, 404), \
          f'Unexpected status: {resp.status_code}'
    self._test('GET /api/v1/load_graphs_json', check)

  def test_load_node_data(self):
    """Test GET /api/v1/load_node_data"""
    def check():
      resp = requests.get(
          self._url('/api/v1/load_node_data'),
          params={'node_data_index': 0},
          timeout=5,
      )
      # 200=success, 404=no data, 500=index invalid - all acceptable
      assert resp.status_code in (200, 404, 500), \
          f'Unexpected status: {resp.status_code}'
    self._test('GET /api/v1/load_node_data', check)

  def test_read_text_file(self):
    """Test GET /api/v1/read_text_file"""
    def check():
      resp = requests.get(
          self._url('/api/v1/read_text_file'),
          params={'path': '/etc/hostname'},
          timeout=5,
      )
      assert resp.status_code == 200, f'Status: {resp.status_code}'
      data = resp.json()
      assert 'content' in data or 'error' in data, \
          f'Unexpected response: {data}'
    self._test('GET /api/v1/read_text_file', check)

  def test_notify_user_provided_model_path(self):
    """Test GET /api/v1/notify_user_provided_model_path"""
    def check():
      resp = requests.get(
          self._url('/api/v1/notify_user_provided_model_path'),
          params={'path': '/tmp/test_model.pt2'},
          timeout=5,
      )
      assert resp.status_code == 200, f'Status: {resp.status_code}'
    self._test('GET /api/v1/notify_user_provided_model_path', check)

  def test_check_new_version(self):
    """Test GET /api/v1/check_new_version"""
    def check():
      resp = requests.get(
          self._url('/api/v1/check_new_version'),
          timeout=10,
      )
      assert resp.status_code == 200, f'Status: {resp.status_code}'
    self._test('GET /api/v1/check_new_version', check)

  def test_upload_file(self):
    """Test POST /apipost/v1/upload"""
    def check():
      # Create a dummy file for upload
      files = {'file': ('test.txt', b'test content', 'text/plain')}
      resp = requests.post(
          self._url('/apipost/v1/upload'),
          files=files,
          timeout=10,
      )
      assert resp.status_code == 200, f'Status: {resp.status_code}'
      data = resp.json()
      assert 'path' in data, f'Missing path in response: {data}'
    self._test('POST /apipost/v1/upload', check)

  def test_update_config(self):
    """Test POST /apipost/v1/update_config"""
    def check():
      config = {
          'model_sources': [],
          'graphs_list': [],
      }
      resp = requests.post(
          self._url('/apipost/v1/update_config'),
          json=config,
          timeout=5,
      )
      # 200=success, 500=config parsing error - both indicate endpoint works
      assert resp.status_code in (200, 500), f'Status: {resp.status_code}'
    self._test('POST /apipost/v1/update_config', check)

  def test_refresh_page(self):
    """Test POST /apipost/v1/refresh_page"""
    def check():
      resp = requests.post(
          self._url('/apipost/v1/refresh_page'),
          json={'url': ''},
          timeout=5,
      )
      assert resp.status_code == 200, f'Status: {resp.status_code}'
    self._test('POST /apipost/v1/refresh_page', check)

  def test_404(self):
    """Test 404 for unknown path"""
    def check():
      resp = requests.get(self._url('/nonexistent/path'), timeout=5)
      assert resp.status_code == 404, f'Status: {resp.status_code}'
    self._test('GET /nonexistent/path (404)', check)

  def test_load_json_and_get_url(self):
    """Test loading JSON via update_config + load_graphs_json (two-step)."""
    def check():
      json_path = 'logs/output_src.json'

      assert os.path.exists(json_path), f'JSON file not found: {json_path}'

      with open(json_path, 'r') as f:
        graphs_data = json.load(f)

      name = os.path.splitext(os.path.basename(json_path))[0]

      assert 'graphs' in graphs_data or 'label' in graphs_data, \
          f'Invalid JSON structure: {list(graphs_data.keys())}'

      graph_url = f'graphs://{name}/0'
      config = {
          'model_sources': [{'url': graph_url}],
          'graphs_list': json.dumps([json.dumps(graphs_data)]),
      }

      # Step 1: store data via update_config
      resp = requests.post(
          self._url('/apipost/v1/update_config'),
          json=config,
          timeout=5,
      )
      assert resp.status_code == 200, \
          f'update_config failed: {resp.status_code}'

      result = resp.json()
      assert 'url' in result, f'Response missing url: {result}'
      full_url = f'{self.base_url}{result["url"]}'

      # Step 2: retrieve via load_graphs_json
      resp = requests.get(
          self._url('/api/v1/load_graphs_json'),
          params={'graph_index': 0},
          timeout=5,
      )
      assert resp.status_code == 200, \
          f'load_graphs_json failed: {resp.status_code}'
      loaded = resp.json()
      assert 'graphs' in loaded or 'label' in loaded, \
          f'Invalid loaded data: {list(loaded.keys())}'

      print(f'\n    JSON file:   {json_path}')
      print(f'    Graph URL:   {graph_url}')
      print(f'    Full URL:    {full_url}')
      print(f'    Label:       {graphs_data.get("label", "N/A")}')
      print(f'    Loaded OK:   True')

      assert full_url.startswith('http://'), \
          f'Invalid URL format: {full_url}'
      assert 'graphs%3A//' in full_url, \
          f'URL missing graphs:// protocol in: {full_url}'

    self._test('Load JSON via load_graphs_json', check)

  def test_load_json_direct_and_get_url(self):
    """Test loading a JSON file and get the visualization URL."""
    def check():
      json_path = 'logs/output_src.json'
      json_path = 'logs/test_model.pt2.json'
      json_path = 'logs/test_model_18.pt2.json'
      json_path = 'Qwen3-0.6B-model_explorer_new_seq128_bs1_layers1_float16.json'

      assert os.path.exists(json_path), f'JSON file not found: {json_path}'

      with open(json_path, 'r') as f:
        graphs_data = json.load(f)

      name = os.path.splitext(os.path.basename(json_path))[0]

      assert 'graphs' in graphs_data or 'label' in graphs_data, \
          f'Invalid JSON structure: {list(graphs_data.keys())}'

      graph_url = f'graphs://{name}/0'
      config = {
          'model_sources': [{'url': graph_url}],
          'graphs_list': json.dumps([json.dumps(graphs_data)]),
      }

      resp = requests.post(
          self._url('/apipost/v1/update_config'),
          json=config,
          timeout=5,
      )
      assert resp.status_code == 200, \
          f'update_config failed: {resp.status_code}'

      result = resp.json()
      assert 'url' in result, f'Response missing url: {result}'
      assert 'graphs' in result, f'Response missing graphs: {result}'

      full_url = f'{self.base_url}{result["url"]}'
      loaded = result['graphs']
      assert loaded is not None, 'graphs is None'
      assert 'graphs' in loaded or 'label' in loaded, \
          f'Invalid loaded data: {list(loaded.keys())}'

      print(f'\n    JSON file:   {json_path}')
      print(f'    Graph URL:   {graph_url}')
      print(f'    Full URL:    {full_url}')
      print(f'    Label:       {graphs_data.get("label", "N/A")}')

      assert full_url.startswith('http://'), \
          f'Invalid URL format: {full_url}'
      assert 'graphs%3A//' in full_url, \
          f'URL missing graphs:// protocol in: {full_url}'

    self._test('Load JSON and get visualization URL', check)

  def test_load_pt_and_get_url(self):
    """Test loading a .pt2 model file via adapter and get the visualization URL."""
    def check():
      pt_path = 'logs/test_model_18.pt2'

      assert os.path.exists(pt_path), f'PT2 file not found: {pt_path}'

      # Step 1: update_config with model path + adapterId
      config = {
          'model_sources': [{
              'url': pt_path,
              'adapterId': 'builtin_pytorch_enhance',
          }],
          'graphs_list': '[]',
      }

      resp = requests.post(
          self._url('/apipost/v1/update_config'),
          json=config,
          timeout=5,
      )
      assert resp.status_code == 200, \
          f'update_config failed: {resp.status_code}'

      result = resp.json()
      assert 'url' in result, f'Response missing url: {result}'

      full_url = f'{self.base_url}{result["url"]}'

      # Step 2: send convert command to adapter
      convert_cmd = {
          'cmdId': 'convert',
          'extensionId': 'builtin_pytorch_enhance',
          'modelPath': pt_path,
          'settings': {'const_element_count_limit': 16},
          'deleteAfterConversion': False, # carefully, do not set in True, pt_path dir will be delete
      }

      resp = requests.post(
          self._url('/apipost/v1/send_command'),
          json=convert_cmd,
          timeout=60,
      )
      assert resp.status_code == 200, \
          f'send_command failed: {resp.status_code}'

      loaded = resp.json()
      assert 'error' not in loaded or loaded.get('error') is None, \
          f'Adapter error: {loaded.get("error")}'
      assert 'graphs' in loaded or 'graphCollections' in loaded, \
          f'Invalid response: {list(loaded.keys())}'

      print(f'\n    PT2 file:    {pt_path}')
      print(f'    Adapter:     builtin_pytorch_enhance')
      print(f'    Full URL:    {full_url}')
      print(f'    Loaded OK:   True')

      assert full_url.startswith('http://'), \
          f'Invalid URL format: {full_url}'

    self._test('Load PT2 and get visualization URL', check)

  def test_from_model_convert_and_get_url(self):
    """Test: model → export to JSON → load JSON → update_config → URL."""
    def check():
      import torch
      import torchvision
      import tempfile
      from dataclasses import asdict
      from model_explorer.pytorch_enhance_adapter_impl import PytorchEnhanceAdapterImpl

      # Step 1: create and export model
      model = torchvision.models.resnet18().eval()
      inputs = (torch.rand([1, 3, 224, 224]),)
      ep = torch.export.export(model, inputs)

      # Step 2: convert to graphs and save as JSON
      # settings = {'const_element_count_limit': 16}
      # adapter = PytorchEnhanceAdapterImpl(ep, settings)
      adapter = PytorchEnhanceAdapterImpl(ep)

      graphs = adapter.convert()
      graphs_data = {'graphs': [asdict(g) for g in graphs['graphs']]}

      ########################################################################
      ## json save and load case
      # tmp_dir = tempfile.mkdtemp()
      # json_path = os.path.join(tmp_dir, 'resnet18.json')
      # with open(json_path, 'w') as f:
      #   json.dump(graphs_data, f)
      # assert os.path.exists(json_path), f'Failed to save JSON: {json_path}'

      # # Step 3: load JSON from file
      # with open(json_path, 'r') as f:
      #   graphs_data = json.load(f)
      ########################################################################
      
      # Step 4: store via update_config
      graph_url = 'graphs://resnet18/0'
      config = {
          'model_sources': [{'url': graph_url}],
          'graphs_list': json.dumps([json.dumps(graphs_data)]),
      }

      resp = requests.post(
          self._url('/apipost/v1/update_config'),
          json=config,
          timeout=5,
      )
      assert resp.status_code == 200, \
          f'update_config failed: {resp.status_code}'

      result = resp.json()
      assert 'url' in result, f'Response missing url: {result}'
      assert 'graphs' in result, f'Response missing graphs: {result}'

      full_url = f'{self.base_url}{result["url"]}'
      loaded = result['graphs']
      assert loaded is not None, 'graphs is None'
      assert 'graphs' in loaded or 'label' in loaded, \
          f'Invalid loaded data: {list(loaded.keys())}'

      print(f'\n    Model:       torchvision resnet18')
      # print(f'    JSON file:   {json_path}')
      print(f'    Graph URL:   {graph_url}')
      print(f'    Full URL:    {full_url}')
      print(f'    Loaded OK:   True')

      assert full_url.startswith('http://'), \
          f'Invalid URL format: {full_url}'
      assert 'graphs%3A//' in full_url, \
          f'URL missing graphs:// protocol in: {full_url}'

    self._test('Model → convert/json → update_config → URL', check)

  def test_from_model_reuse_and_get_url(self):
    """Test: model → visualize_pytorch(reuse_server=True) → URL."""
    def check():
      import torch
      import torchvision
      import model_explorer

      # Step 1: create and export model
      model = torchvision.models.resnet18().eval()
      inputs = (torch.rand([1, 3, 224, 224]),)
      ep = torch.export.export(model, inputs)

      # Step 2: use visualize_pytorch with reuse_server
      host, port = self.base_url.replace('http://', '').split(':')
      model_explorer.visualize_pytorch(
          name='resnet18_reuse',
          exported_program=ep,
          reuse_server=True,
          reuse_server_host=host,
          reuse_server_port=int(port),
      )

      # Step 3: verify data is loaded on server
      resp = requests.get(
          self._url('/api/v1/load_graphs_json'),
          params={'graph_index': 0},
          timeout=10,
      )
      assert resp.status_code == 200, \
          f'load_graphs_json failed: {resp.status_code}'
      loaded = resp.json()
      assert 'graphs' in loaded or 'label' in loaded, \
          f'Invalid loaded data: {list(loaded.keys())}'

      # Build the expected URL
      from urllib.parse import quote
      url_data = json.dumps({'models': [{'url': 'graphs://resnet18_reuse/0'}]})
      full_url = f'{self.base_url}/?data={quote(url_data)}'

      print(f'\n    Model:       torchvision resnet18')
      print(f'    Graph URL:   graphs://resnet18_reuse/0')
      print(f'    Full URL:    {full_url}')
      print(f'    Loaded OK:   True')

      assert full_url.startswith('http://'), \
          f'Invalid URL format: {full_url}'

    self._test('Model → visualize_pytorch(reuse) → URL', check)

  def run_all(self):
    """Run all tests."""
    print(f'\nTesting API at: {self.base_url}\n')

    print('Health:')
    self.test_check_health()

    print('\nExtensions:')
    self.test_get_extensions()

    print('\nCommands:')
    self.test_send_command_get()
    self.test_send_command_post()

    print('\nData Loading:')
    self.test_load_graphs_json()
    self.test_load_node_data()
    self.test_read_text_file()

    print('\nFile Operations:')
    self.test_upload_file()
    self.test_notify_user_provided_model_path()

    print('\nConfig:')
    self.test_update_config()
    self.test_refresh_page()

    print('\nMisc:')
    self.test_check_new_version()
    self.test_index_html()
    self.test_404()

    print('\nJSON URL:')
    self.test_load_json_and_get_url()

    print('\nJSON Direct URL:')
    self.test_load_json_direct_and_get_url()

    print('\nPT2 URL:')
    self.test_load_pt_and_get_url()

    print('\nFrom Model Convert JSON URL:')
    self.test_from_model_convert_and_get_url()

    print('\nFrom Model Reuse URL:')
    self.test_from_model_reuse_and_get_url()

    # Summary
    total = self.passed + self.failed
    print(f'\n{"="*50}')
    print(f'Results: {self.passed}/{total} passed, {self.failed} failed')

    if self.errors:
      print('\nFailed tests:')
      for name, error in self.errors:
        print(f'  - {name}: {error}')

    return 0 if self.failed == 0 else 1


def main():
  parser = argparse.ArgumentParser(
      description='Test Model Explorer Flask API endpoints',
  )
  parser.add_argument(
      '--host', default='127.0.0.1',
      help='Server host (default: 127.0.0.1)',
  )
  parser.add_argument(
      '--port', type=int, default=8080,
      help='Server port (default: 8080)',
  )
  args = parser.parse_args()

  base_url = f'http://{args.host}:{args.port}'
  tester = ApiTest(base_url)

  # Check if server is reachable
  try:
    requests.get(f'{base_url}/check_health', timeout=3)
  except requests.RequestException:
    print(f'Error: Cannot connect to server at {base_url}')
    print('Make sure the server is running first:')
    print(f'  python logs/123.py --mode view logs/output.json')
    sys.exit(1)

  sys.exit(tester.run_all())


if __name__ == '__main__':
  main()
