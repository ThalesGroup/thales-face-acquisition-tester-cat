"""
MIT License

Copyright (c) 2017 liukuang
Copyright (c) 2026 Thales

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

=====

Implementation of the AE-Net model (convolutional face anti-spoofing network, in the spirit of the AE-Net of the face-anti-spoofing literature): 
> a stack of convolutional stages with batch normalization, progressive pooling and a two-layer fully-connected head.

@inproceedings{CelebA-Spoof,
    title={CelebA-Spoof: Large-Scale Face Anti-Spoofing Dataset with Rich Annotations},
    author={Zhang, Yuanhan and Yin, Zhenfei and Li, Yidong and Yin, Guojun and Yan, Junjie and Shao, Jing and Liu, Ziwei},
    booktitle={European Conference on Computer Vision (ECCV)},
    year={2020}
}

=====

Based on ResNet-18 https://github.com/charlieokonomiyaki/pytorch-resnet18-cifar10 (MIT License)

"""

import torch.nn as nn
import torch.nn.functional as F

class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1, downsample = False):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1   = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(planes)

        # AENet downsample operation if stride > 1
        if stride > 1 and downsample:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_planes, planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes)
            )
        else:
            self.downsample = None

    def forward(self, x):
        out  = F.relu(self.bn1(self.conv1(x)))
        out  = self.bn2(self.conv2(out))
        out += x if self.downsample is None else self.downsample(x)
        out  = F.relu(out)
        return out
        
class AENet_like_ResNet(nn.Module):
    """
    Class for an AENet-like antispoofing model.
    """
    def __init__(self, block = BasicBlock, num_blocks=[2, 2, 2, 2]):
        super(AENet_like_ResNet, self).__init__()
        self.in_planes = 64

        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.layer1  = self._make_layer(block, 64, num_blocks[0], stride=1)
        self.layer2  = self._make_layer(block, 128, num_blocks[1], stride=2)
        self.layer3  = self._make_layer(block, 256, num_blocks[2], stride=2)
        self.layer4  = self._make_layer(block, 512, num_blocks[3], stride=2)

        self.bn1   = nn.BatchNorm2d(64)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # AENet-like heads 
        self.fc_attribute = nn.Linear(512 * block.expansion, 40)
        self.fc_attack    = nn.Linear(512 * block.expansion, 11)
        self.fc_light     = nn.Linear(512 * block.expansion, 5)
        self.fc_live      = nn.Linear(512 * block.expansion, 2)

    def _make_layer(self, block, planes, num_blocks, stride):
        # Checks whether to apply downsampling
        downsample_cond_1 = self.in_planes != planes*block.expansion 
        downsample_cond_2 = stride != 1
        # Constructs the downsampling layers
        layers = []
        layers.append(
            block(self.in_planes, planes, stride, downsample_cond_1 and downsample_cond_2)
        )
        self.in_planes = planes * block.expansion
        for stride in range(1, num_blocks):
            layers.append(block(self.in_planes, planes, stride))
        # Returns subnet
        return nn.Sequential(*layers)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.maxpool(out)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = F.avg_pool2d(out, 7)
        out = out.view(out.size(0), -1)
        # No need to compute the AENet-like heads beside the antispoof prediction
        out = self.fc_live(out)
        return out

if __name__ == "__main__":
    mod = AENet_like_ResNet()
    # print(mod)