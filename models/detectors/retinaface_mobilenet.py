"""
MIT License 

Copyright (c) 2019 Biubug6
Copyright (c) Microsoft Corporation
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

Implementation of a RetinaFace with a mobilenet CNN backbone.

Based on https://github.com/biubug6/Pytorch_Retinaface (MIT License)
and Ross Girshick's Fast-RCNN NMS process: https://github.com/rbgirshick/fast-rcnn (MIT License)
"""

import torch
import torch.nn as nn
import torchvision.models._utils as _utils

from .retinaface import conv_bn, conv_dw
from .retinaface import FPN, SSH, ClassHead, BboxHead, LandmarkHead

class MobileNetV1(nn.Module):
    """
    Classic implementation of the MobileNet network using depthwise separable
    convolutional blocks as in https://arxiv.org/abs/1704.04861 and developped
    for the ImageNet (1,000 classes) dataset.
    """
    def __init__(
            self: object
        ) -> None:
        super(MobileNetV1, self).__init__()
        self.stage1 = nn.Sequential(            # Reduction factor
            conv_bn(3, 8, 2, leaky = 0.1),      # 3
            conv_dw(8, 16, 1),                  # 7
            conv_dw(16, 32, 2),                 # 11
            conv_dw(32, 32, 1),                 # 19
            conv_dw(32, 64, 2),                 # 27
            conv_dw(64, 64, 1),                 # 43
        )
        self.stage2 = nn.Sequential(
            conv_dw(64, 128, 2),                # 43 + 16 = 59
            conv_dw(128, 128, 1),               # 59 + 32 = 91
            conv_dw(128, 128, 1),               # 91 + 32 = 123
            conv_dw(128, 128, 1),               # 123 + 32 = 155
            conv_dw(128, 128, 1),               # 155 + 32 = 187
            conv_dw(128, 128, 1),               # 187 + 32 = 219
        )
        self.stage3 = nn.Sequential(
            conv_dw(128, 256, 2),               # 219 +3 2 = 241
            conv_dw(256, 256, 1),               # 241 + 64 = 301
        )
        self.avg = nn.AdaptiveAvgPool2d((1,1))
        self.fc = nn.Linear(256, 1000)

    def forward(
            self: object, 
            x
        ):
        """
        Forward pass through the network.

        Arguments
        ---------
            x: (Tensor) batch of inputs (e.g. images)
        Returns
        -------
            Tensor of predictions for each element of batch x
        """
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.avg(x)
        x = x.view(-1, 256)
        x = self.fc(x)
        return x

class RetinaFace_MobileNet(nn.Module):
    """
    Implementation of RetinaFace based on:
    > https://github.com/biubug6/Pytorch_Retinaface 
    but implemented with a MobileNet backbone.
    """
    def __init__(
            self: object,  
            phase: str = "train"
        ) -> None:
        """
        Initializes the model.

        Arguments
        ---------
            config: (dictionary) settings of the network
            phase: (string) indicates the training or testing phase
        
        Returns
        -------
            None
        """
        super(RetinaFace_MobileNet,self).__init__()

        self.name = "retinaFaceMobileNet"
        self.phase = phase
        self.decay1 = 190
        self.decay2 = 220
        self.return_layers = {"stage1": 1, "stage2": 2, "stage3": 3}
        self.in_channel = 32
        self.out_channel = 64
        
        backbone = MobileNetV1()
        
        # Uses torchvision utility to retrieve the output of some
        # intermediary layers of the backbone (e.g. layers 1 to 3)
        self.body = _utils.IntermediateLayerGetter(backbone, self.return_layers)

        #########################################################
        # NOTE: This implementation was designed to take the    #
        # feature maps from 3 layers of the backbone. The paper #
        # states using up to 6 layers (P2-P5/P6)                #
        #########################################################

        fpn_num = 3

        # Declares the sizes of the input and output channels
        in_channels_stage2 = self.in_channel
        in_channels_list = [              # e.g. mobilenetv1 = 32
            in_channels_stage2 * 2,       # 64
            in_channels_stage2 * 4,       # 128
            in_channels_stage2 * 8,       # 256
        ]
        out_channels = self.out_channel # 256

        # Declares the neck of the model
        self.fpn  = FPN(in_channels_list, out_channels)
        self.ssh1 = SSH(out_channels, out_channels)
        self.ssh2 = SSH(out_channels, out_channels)
        self.ssh3 = SSH(out_channels, out_channels)

        # Declares the head of the model
        self.ClassHead = self._make_class_head(fpn_num=fpn_num, in_channels=self.out_channel)
        self.BboxHead = self._make_bbox_head(fpn_num=fpn_num, in_channels=self.out_channel)
        self.LandmarkHead = self._make_landmark_head(fpn_num=fpn_num, in_channels=self.out_channel)

    def _make_class_head(
            self: object,
            fpn_num: int = 3,
            in_channels: int = 64,
            anchor_num: int = 2
        ) -> nn.ModuleList:
        """
        Generates the classification heads of the RetinaFace network.
        
        Arguments
        ---------
            fpn_num: (int) number of FPN+SSH layers to construct a head for
            in_channels: (int) number of channels output by the FPN+SSH neck at
                               each layer
            anchor_num: (int) number of anchor regions classified at each head
        Returns
        -------
            A list of Classification Head modules, 1 for each FPN layer
        """
        classhead = nn.ModuleList()
        for i in range(fpn_num):
            classhead.append(ClassHead(in_channels, anchor_num))
        return classhead
    
    def _make_bbox_head(
            self: object,
            fpn_num: int = 3,
            in_channels: int = 64,
            anchor_num: int = 2
        ) -> nn.ModuleList:
        """
        Generates the bounding box heads of the RetinaFace network.
        
        Arguments
        ---------
            fpn_num: (int) number of FPN+SSH layers to construct a head for
            in_channels: (int) number of channels output by the FPN+SSH neck at
                               each layer
            anchor_num: (int) number of anchor regions to bound at each head
        Returns
        -------
            A list of Bounding Box Head modules, 1 for each FPN layer
        """
        bboxhead = nn.ModuleList()
        for i in range(fpn_num):
            bboxhead.append(BboxHead(in_channels, anchor_num))
        return bboxhead

    def _make_landmark_head(
            self: object,
            fpn_num: int = 3,
            in_channels: int = 64,
            anchor_num: int = 2
        ) -> nn.ModuleList:
        """
        Generates the landmark heads of the RetinaFace network.
        
        Arguments
        ---------
            fpn_num: (int) number of FPN+SSH layers to construct a head for
            in_channels: (int) number of channels output by the FPN+SSH neck at
                               each layer
            anchor_num: (int) number of anchor regions to landmark at each head
        Returns
        -------
            A list of Landmark Head modules, 1 for each FPN layer
        """
        landmarkhead = nn.ModuleList()
        for _ in range(fpn_num):
            landmarkhead.append(LandmarkHead(in_channels, anchor_num))
        return landmarkhead

    def forward(
            self,
            inputs
        ):
        """
        Forward pass through the network.

        Arguments
        ---------
            input: (Tensor) batch of inputs (e.g. images)
        Returns
        -------
            Tensor of predictions for each element of batch x
        """
        
        # Backbone: (retrieves the intermediary layers from the backbone model)
        out = self.body(inputs)

        # Neck (1): Pass the intermediary layers to the FPN
        fpn = self.fpn(out)

        # Neck (2): Pass the FPN results to the SSH neck
        feature1 = self.ssh1(fpn[0])
        feature2 = self.ssh2(fpn[1])
        feature3 = self.ssh3(fpn[2])
        features = [feature1, feature2, feature3]

        # HEAD (1): bounding box regression
        bbox_regressions = [self.BboxHead[i](feature) for i, feature in enumerate(features)]
        bbox_regressions = torch.cat(bbox_regressions, dim=1)

        # HEAD (2): classification
        classifications = [self.ClassHead[i](feature) for i, feature in enumerate(features)]
        classifications = torch.cat(classifications,dim=1)

        # HEAD (3): landmark regresssion
        ldm_regressions = [self.LandmarkHead[i](feature) for i, feature in enumerate(features)]
        ldm_regressions = torch.cat(ldm_regressions, dim=1)

        output = (bbox_regressions, ldm_regressions, classifications)

        return output