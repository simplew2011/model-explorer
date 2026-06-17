import os
os.environ['CUDA_VISIBLE_DEVICES'] = '7'

# export CUDA_VISIBLE_DEVICES=0
import os
import ssl
import tempfile
import urllib.request
import torch
import torchvision

import model_explorer


# Get mobilnet v2 pytorch model as an example.
# model = torchvision.models.mobilenet_v2().eval()
model = torchvision.models.resnet18().eval()

inputs = (torch.rand([1, 3, 224, 224]),)
ep = torch.export.export(model, inputs)
# torch.export.save(ep, './logs/test_model_18.pt2')

# Visualize
model_explorer.visualize_pytorch('mobilenet', exported_program=ep)
# model_explorer.visualize('./logs/test_model_18.pt2')


'''
cd /cx8k/fs101/wzp/code/0929/model-explorer/src/ui
npx ng build model_explorer --configuration=development
cp -r /cx8k/fs101/wzp/code/0929/model-explorer/src/ui/dist/model_explorer/browser/* /cx8k/fs101/wzp/code/0929/model-explorer/src/server/package/src/model_explorer/web_app/
'''