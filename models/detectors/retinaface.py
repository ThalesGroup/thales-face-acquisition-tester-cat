"""
MIT License 

Copyright (c) 2019 Biubug6
Copyright (c) Microsoft Corporation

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

Implementation of a RetinaFace with a ResNet CNN backbone.

Based on https://github.com/biubug6/Pytorch_Retinaface (MIT License)
and Ross Girshick's Fast-RCNN NMS process (MIT License)
"""

import numpy as np
import torch
import torch.nn as nn
import torchvision.models._utils as _utils

from itertools import product
from math import ceil

from torchvision import models

def conv_bn_no_relu(
        inp: int, 
        out: int, 
        stride: int
    ) -> nn.Sequential:
    """
    3x3/s=<stride> Convolution with batch normalization 
    input size:  (n_batch, inp, H_inp, W_inp)
    output size: (n_batch, out, H_out, W_out) 

    Note: the convolution operation does not use biases.

    Check PyTorch's documentation:
    > https://pytorch.org/docs/stable/generated/torch.nn.Conv2d.html
    > https://pytorch.org/docs/stable/generated/torch.nn.BatchNorm2d.html
    
    Arguments
    ---------
        int: (integer) number of channels in the input image/feature map
        out: (integer) number of channels in the output feature map
        stride: (integer) stride of the convolution
    Returns
    -------
        Sequential container of PyTorch modules producing a model block
    """
    return nn.Sequential(
        nn.Conv2d(inp, out, 3, stride, 1, bias=False),
        nn.BatchNorm2d(out),
    )

def conv_bn1X1(
        inp: int, 
        out: int, 
        stride: int = 1, 
        leaky: float = 0.
    ) -> nn.Sequential:
    """
    1x1/s=<stride> Convolution with batch normalization, leaky ReLU 
    input size:  (n_batch, inp, H_inp, W_inp)
    output size: (n_batch, out, H_out, W_out) 

    Note: the convolution operation does not use biases.

    Check PyTorch's documentation:
    > https://pytorch.org/docs/stable/generated/torch.nn.Conv2d.html
    > https://pytorch.org/docs/stable/generated/torch.nn.BatchNorm2d.html
    > https://pytorch.org/docs/stable/generated/torch.nn.LeakyReLU.html
    
    Arguments
    ---------
        int: (integer) number of channels in the input image/feature map
        out: (integer) number of channels in the output feature map
        stride: (integer) stride of the convolution
        leaky: (integer) controls the angle of the negative slope (0 equiv ReLU)
    Returns
    -------
        Sequential container of PyTorch modules producing a model block
    """
    return nn.Sequential(
        nn.Conv2d(inp, out, 1, stride, padding=0, bias=False),
        nn.BatchNorm2d(out),
        nn.LeakyReLU(negative_slope=leaky, inplace=True)
    )

###################################
# GENERIC MODEL STRUCTURE FOR SSH #
###################################

class SSH(nn.Module):
    """
    Inspired by the implementation of the Single-Stage Headless face detector as in
    https://arxiv.org/abs/1708.03979, this SSH block is part of the context module 
    used by the RetinaFace model.

    original SSH context module:
        x
        └─> conv3x3+ReLU ─> chans//2 ─> conv3x3+ReLU ─> chans//2 ─────────────────> CONCAT
                                  └───> conv3x3+ReLU ─> conv3x3+ReLU ─> chans//2 ─> CONCAT

    RetinaFace SSH context module:
        x
        ├─> conv3x3 ──────> chans//2 ────────────────────────────> CONCAT
        └─> conv5x5+ReLU ─> chans//4 ─> conv5x5 ─────────────────> CONCAT
                                  └───> conv7x7+ReLU ─> conv7x7 ─> CONCAT

    NOTE: 
        RetinaFace mentions replacing all 3x3 convolution layers and lateral connections and
        context modules by the deformable convolution network (DCN) as in https://arxiv.org/abs/1703.06211
        and https://arxiv.org/abs/1811.11168. This is not found here.
        In Table 3, ablation experiments mention removing the DCN for testing, highlighting a marginal
        loss in mAP performance.
    """
    def __init__(self, in_channel, out_channel):
        super(SSH, self).__init__()

        # Checks that 
        assert out_channel % 4 == 0
        leaky = 0

        if (out_channel <= 64):
            leaky = 0.1

        self.conv3X3 = conv_bn_no_relu(in_channel, out_channel//2, stride=1)

        self.conv5X5_1 = conv_bn(in_channel, out_channel//4, stride=1, leaky = leaky)
        self.conv5X5_2 = conv_bn_no_relu(out_channel//4, out_channel//4, stride=1)

        self.conv7X7_2 = conv_bn(out_channel//4, out_channel//4, stride=1, leaky = leaky)
        self.conv7x7_3 = conv_bn_no_relu(out_channel//4, out_channel//4, stride=1)

    def forward(
            self: object, 
            input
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
        conv3X3 = self.conv3X3(input)

        conv5X5_1 = self.conv5X5_1(input)
        conv5X5 = self.conv5X5_2(conv5X5_1)

        conv7X7_2 = self.conv7X7_2(conv5X5_1)
        conv7X7 = self.conv7x7_3(conv7X7_2)

        out = torch.cat([conv3X3, conv5X5, conv7X7], dim=1)
        out = torch.nn.functional.relu(out)
        return out

###################################
# GENERIC MODEL STRUCTURE FOR FPN #
###################################

class FPN(nn.Module):
    """
    RetinaFace employs a Feature Pyramid Network (levels P2 to P5-P6) computed
    from the output feature maps of a ResNet residual stage (C2 to C5) as in 
    https://arxiv.org/abs/1905.00641.

    NOTE (1): original paper on FPN: https://arxiv.org/abs/1612.03144
    
    NOTE (2): This implementation was designed to take the feature maps from 
              3 layers of the backbone. The paper states using up to 6 layers 
              (P2-P5/P6)
    """
    def __init__(
            self: object,
            in_channels_list: list,
            out_channels: int
        ):
        super(FPN,self).__init__()

        leaky = 0
        if (out_channels <= 64):
            leaky = 0.1

        self.output1 = conv_bn1X1(in_channels_list[0], out_channels, stride = 1, leaky = leaky)
        self.output2 = conv_bn1X1(in_channels_list[1], out_channels, stride = 1, leaky = leaky)
        self.output3 = conv_bn1X1(in_channels_list[2], out_channels, stride = 1, leaky = leaky)

        self.merge1 = conv_bn(out_channels, out_channels, leaky = leaky)
        self.merge2 = conv_bn(out_channels, out_channels, leaky = leaky)

    def forward(
            self: object, 
            input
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
        input = list(input.values())

        # Retrieves the lateral connections
        output1 = self.output1(input[0]) # e.g. [1,64,71,128]
        output2 = self.output2(input[1]) # e.g. [1,64,36,64]
        output3 = self.output3(input[2]) # e.g. [1,64,18,32]

        # Performs top-down interpolation P4 -> P3
        size_up3 = [output2.size(2), output2.size(3)]
        up3 = torch.nn.functional.interpolate(output3, size=size_up3, mode="nearest") # e.g. [1,64,36,64]
        output2 = output2 + up3
        output2 = self.merge2(output2)

        # Performs top-down interpolation P3 -> P2
        size_up2 = [output1.size(2), output1.size(3)]
        up2 = torch.nn.functional.interpolate(output2, size=size_up2, mode="nearest") # e.g. [1,64,71,128]
        output1 = output1 + up2
        output1 = self.merge1(output1)

        out = [output1, output2, output3]
        
        return out

###########################################
# GENERIC MODEL STRUCTURE FOR MobileNetV1 #
###########################################

def conv_bn(
        inp: int, 
        out: int, 
        stride: int = 1, 
        leaky: float = 0.
    ) -> nn.Sequential:
    """
    3x3/s=<stride> Convolution with batch normalization, leaky ReLU 
    input size:  (n_batch, inp, H_inp, W_inp)
    output size: (n_batch, out, H_out, W_out) 

    Note: the convolution operation does not use biases.

    Check PyTorch's documentation:
    > https://pytorch.org/docs/stable/generated/torch.nn.Conv2d.html
    > https://pytorch.org/docs/stable/generated/torch.nn.BatchNorm2d.html
    > https://pytorch.org/docs/stable/generated/torch.nn.LeakyReLU.html
    
    Arguments
    ---------
        int: (integer) number of channels in the input image/feature map
        out: (integer) number of channels in the output feature map
        stride: (integer) stride of the convolution
        leaky: (integer) controls the angle of the negative slope (0 equiv ReLU)
    Returns
    -------
        Sequential container of PyTorch modules producing a model block
    """
    return nn.Sequential(
        nn.Conv2d(inp, out, 3, stride, 1, bias=False),
        nn.BatchNorm2d(out),
        nn.LeakyReLU(negative_slope=leaky, inplace=True)
    )
    
def conv_dw(
        inp: int, 
        out: int, 
        stride: int = 1,  
        leaky: float = 0.1
    ) -> nn.Sequential:
    """
    Depth-wise convolution introduced by Howard et al. in "MobileNets: Efficient 
    Convolutional Neural Networks for Mobile Vision Applications," (2017). 
    > https://arxiv.org/abs/1704.04861

    page 2:
        depthwise separable convolutions which is a form of factorized convolutions
        which factorize a standard convolution into a depthwise convolution and a 
        1x1 convolution called a pointwise convolution. For MobileNets the depthwise 
        convolution applies a single filter to each input channel. The pointwise 
        convolution then applies a 1x1 convolution to combine the outputs the depthwise 
        convolution. A standard convolution both filters and combines inputs into a new 
        set of outputs in one step. The depthwise separable convolution splits this into two 
        layers, a separate layer for filtering and a separate layer for combining. This 
        factorization has the effect of drastically reducing computation and model size.
    
    Note: the convolution operation does not use biases.

    Check PyTorch's documentation:
    > https://pytorch.org/docs/stable/generated/torch.nn.Conv2d.html
    > https://pytorch.org/docs/stable/generated/torch.nn.BatchNorm2d.html
    > https://pytorch.org/docs/stable/generated/torch.nn.LeakyReLU.html
    
    Arguments
    ---------
        int: (integer) number of channels in the input image/feature map
        out: (integer) number of channels in the output feature map
        stride: (integer) stride of the convolution
        leaky: (integer) controls the angle of the negative slope (0 equiv ReLU)
    Returns
    -------
        Sequential container of PyTorch modules producing a model block
    """
    return nn.Sequential(
        # Depthwise convolution
        nn.Conv2d(inp, inp, 3, stride, 1, groups=inp, bias=False),
        nn.BatchNorm2d(inp),
        nn.LeakyReLU(negative_slope=leaky,inplace=True),
        # Pointwise convolution
        nn.Conv2d(inp, out, 1, 1, 0, bias=False),
        nn.BatchNorm2d(out),
        nn.LeakyReLU(negative_slope=leaky,inplace=True),
    )

class ClassHead(nn.Module):
    def __init__(
            self: object,
            in_channels: int = 512,
            num_anchors: int = 3
        ) -> None:
        """
        Generates a Classification head for the RetinaFace network.

        Arguments
        ---------
            in_channels: (int) number of channels output by a FPN+SSH neck at
                               a given layer
            anchor_num: (int) number of anchor regions generated at the head

        Returns
        -------
            None
        """
        super(ClassHead,self).__init__()
        self.num_anchors = num_anchors
        self.conv1x1 = nn.Conv2d(in_channels, self.num_anchors*2, kernel_size=(1,1), stride=1, padding=0)

    def forward(
            self: object,
            x
        ):
        """
        Outputs a set of classification prediction shaped as [n_batch,num_anchors,2]

        Arguments
        ---------
            x: (Tensor) batch of tensor features output by a FPN+SSH head
        """
        out = self.conv1x1(x)
        out = out.permute(0,2,3,1).contiguous()
        return out.view(out.shape[0], -1, 2)

class BboxHead(nn.Module):
    def __init__(
            self: object,
            in_channels: int = 512,
            num_anchors: int = 3
        ) -> None:
        """
        Generates a Bounding Box head for the RetinaFace network.

        Arguments
        ---------
            in_channels: (int) number of channels output by a FPN+SSH neck at
                               a given layer
            anchor_num: (int) number of anchor regions generated at the head

        Returns
        -------
            None
        """
        super(BboxHead,self).__init__()
        self.conv1x1 = nn.Conv2d(in_channels,num_anchors*4,kernel_size=(1,1),stride=1,padding=0)

    def forward(
            self: object,
            x
        ):
        """
        Outputs a set of bounding box prediction shaped as [n_batch,num_anchors,4]

        Arguments
        ---------
            x: (Tensor) batch of tensor features output by a FPN+SSH head
        """
        out = self.conv1x1(x)
        out = out.permute(0,2,3,1).contiguous()
        return out.view(out.shape[0], -1, 4)

class LandmarkHead(nn.Module):
    def __init__(
            self: object,
            in_channels: int = 512,
            num_anchors: int = 3
        ) -> None:
        """
        Generates a Landmark head for the RetinaFace network.

        Arguments
        ---------
            in_channels: (int) number of channels output by a FPN+SSH neck at
                               a given layer
            anchor_num: (int) number of anchor regions generated at the head        

        Returns
        -------
            None
        """
        super(LandmarkHead,self).__init__()
        self.conv1x1 = nn.Conv2d(in_channels,num_anchors*10,kernel_size=(1,1),stride=1,padding=0)

    def forward(
            self: object,
            x
        ):
        """
        Outputs a set of landmark prediction shaped as [n_batch,num_anchors,10]

        Arguments
        ---------
            x: (Tensor) batch of tensor features output by a FPN+SSH head
        """
        out = self.conv1x1(x)
        out = out.permute(0,2,3,1).contiguous()
        return out.view(out.shape[0], -1, 10)

#############################################
# BACKBONE AND NECK OF THE RETINAFACE MODEL #
#############################################

class RetinaFace(nn.Module):
    """
    Implementation of RetinaFace done by https://github.com/biubug6/Pytorch_Retinaface
    """
    def __init__(
            self: object, 
            config: dict = None, 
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
        super(RetinaFace,self).__init__()

        backbone = None

        backbone = models.resnet50()

        # Uses torchvision utility to retrieve the output of some
        # intermediary layers of the backbone (e.g. layers 1 to 3)
        self.body = _utils.IntermediateLayerGetter(backbone,  {"layer2": 1, "layer3": 2, "layer4": 3})

        #########################################################
        # NOTE: This implementation was designed to take the    #
        # feature maps from 3 layers of the backbone. The paper #
        # states using up to 6 layers (P2-P5/P6)                #
        #########################################################

        fpn_num = 3

        # Declares the sizes of the input and output channels
        in_channels_stage2 = 256
        in_channels_list = [              # e.g. mobilenetv1 = 32
            in_channels_stage2 * 2,       # 64
            in_channels_stage2 * 4,       # 128
            in_channels_stage2 * 8,       # 256
        ]
        out_channels = 256 # 256

        # Declares the neck of the model
        self.fpn = FPN(in_channels_list, out_channels)
        self.ssh1 = SSH(out_channels, out_channels)
        self.ssh2 = SSH(out_channels, out_channels)
        self.ssh3 = SSH(out_channels, out_channels)

        # Declares the head of the model
        self.ClassHead = self._make_class_head(fpn_num=fpn_num, in_channels=256)
        self.BboxHead = self._make_bbox_head(fpn_num=fpn_num, in_channels=256)
        self.LandmarkHead = self._make_landmark_head(fpn_num=fpn_num, in_channels=256)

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
            self: object,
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
    
###################
# PRIOR GENERATOR #
###################

class Anchors(object):
    """
    Class used to generate anchor boxes for the retinaface algorithm.
    """
    def __init__(
            self: object, 
            min_sizes, 
            steps, 
            clip,
            image_size: tuple
        ) -> None:
        """
        Initializes the anchor boxes used for the RetinaFace model.

        Arguments
        ---------
            config: (dict) settings of the underlying network
            image_size: (tuple) image size of the image to create anchor boxes for. (height, width)

        Returns
        -------
            None
        """
        super(Anchors, self).__init__()
        self.min_sizes = min_sizes
        self.steps = steps
        self.clip = clip
        self.image_size = image_size
        # Computes a list of pre-defined rectangles' widths and heights defining areas of the base
        # image for which a feature map (generated by a backbone network) will be extracted.
        # If image_size = (640, 640) and step = {8, 16, 32}, feature maps of size 80², 40², 20² 
        # will be extracted.
        self.feature_maps = [[ceil(self.image_size[0]/step), ceil(self.image_size[1]/step)] 
                             for step in self.steps]

    def forward(
            self: object
        ) -> torch.Tensor:
        """
        Generates a list of propsective anchor boxes for object detection as part of the retinaface
        algorithm. Anchors are tuple of [X_center, Y_center, W, H]. Values are relative to the image's 
        size.

        Arguments
        ---------
            None
        
        Returns
        -------
            Tensor of anchor coordinates
        """
        anchors = []
        # if the longest side of the image is normalized to 1, generates the relative position of an 
        # anchor box's center in the image along with their width and height
        for k, f in enumerate(self.feature_maps):
            min_sizes = self.min_sizes[k]
            for i, j in product(range(f[0]), range(f[1])):
                for min_size in min_sizes:
                    w = min_size / self.image_size[1]
                    h = min_size / self.image_size[0]
                    dense_cx = [x * self.steps[k] / self.image_size[1] for x in [j + 0.5]]
                    dense_cy = [y * self.steps[k] / self.image_size[0] for y in [i + 0.5]]
                    for x_center, y_center in product(dense_cx, dense_cy):
                        anchors += [x_center, y_center, w, h]
        # Formats the anchor box coordinates as a Tensor
        output = torch.Tensor(anchors).view(-1, 4)
        if self.clip:
            output.clamp_(max=1, min=0)
        return output

# Generates anchor boxes
anchor_boxes = Anchors(
    min_sizes = [[16, 32], [64, 128], [256, 512]], 
    steps = [8, 16, 32],
    clip = False,
    image_size=(640, 640)
)

################################
# BOUNDING BOX POST-PROCESSING #
################################

def py_cpu_nms(dets, thresh):
    """
    Pure Python NMS baseline.
    
    # --------------------------------------------------------
    # Fast R-CNN
    # Copyright (c) 2015 Microsoft
    # Licensed under The MIT License [see LICENSE for details]
    # Written by Ross Girshick
    # --------------------------------------------------------
    """
    
    x1 = dets[:, 0]
    y1 = dets[:, 1]
    x2 = dets[:, 2]
    y2 = dets[:, 3]
    scores = dets[:, 4]

    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()[::-1]

    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        w = np.maximum(0.0, xx2 - xx1 + 1)
        h = np.maximum(0.0, yy2 - yy1 + 1)
        inter = w * h
        ovr = inter / (areas[i] + areas[order[1:]] - inter)

        inds = np.where(ovr <= thresh)[0]
        order = order[inds + 1]

    return keep

def decode(loc, priors, variances):
    """
    Decodes locations from predictions using priors to undo the encoding done 
    to obtain the offset regression during training.

    Arguments
    ---------
        loc (tensor): location predictions for loc layers,
            Shape: [num_priors,4]
        priors (tensor): Prior boxes in center-offset form.
            Shape: [num_priors,4].
        variances: (list[float]) Variances of priorboxes
    
    Returns
    -------
        decoded bounding box predictions
    """

    boxes = torch.cat(
        (priors[:, :, :2] + loc[:, :, :2] * variances[0] * priors[:, :, 2:], 
         priors[:, :, 2:4] * torch.exp(loc[:, :, 2:4] * variances[1])), 
        2)
    
    boxes[:, :, :2]  -= boxes[:, :, 2:4] / 2
    boxes[:, :, 2:4] += boxes[:, :, :2] # SHIFT TO top-left bottom-right setup
    return boxes

def decode_landm(pre, priors, variances):
    """
    Decodes landmarks from predictions using priors to undo the encoding 
    done to obtain the offset regression during training.
    
    Arguments
    ---------
        pre (tensor): landm predictions for loc layers,
            Shape: [num_priors,10]
        priors (tensor): Prior boxes in center-offset form.
            Shape: [num_priors,4].
        variances: (list[float]) Variances of priorboxes

    Returns
    -------
        decoded landm predictions
    """
    landms = torch.cat(
        (priors[:, :, :2] + pre[:, :, :2] * variances[0] * priors[:, :, 2:4],
         priors[:, :, :2] + pre[:, :, 2:4] * variances[0] * priors[:, :, 2:4],
         priors[:, :, :2] + pre[:, :, 4:6] * variances[0] * priors[:, :, 2:4],
         priors[:, :, :2] + pre[:, :, 6:8] * variances[0] * priors[:, :, 2:4],
         priors[:, :, :2] + pre[:, :, 8:10] * variances[0] * priors[:, :, 2:4]), 
        dim=2)
    return landms

def keep_best_prediction(final_preds, candidates, landms):
    """
    
    """
    if len(final_preds) > 1:
        
        idx = np.argmax(final_preds[:,4])
        final_preds = final_preds[idx:idx+1,:]
        
    else:
        final_preds = torch.Tensor(np.concatenate((candidates, landms), axis=1))
        
    return final_preds

def bbox_iou(preds, truths, threshold): 
    # if no detection was done, performs early exit
    if preds.size(0) == 0:
        return None, [False for _ in range(len(truths))]
    # Retrieves confidence scores and ground truths, converted from 
    # width/height to coordinates
    scores = preds[:,-1].tolist()
    truths[:,2] += truths[:,0]
    truths[:,3] += truths[:,1]
    # Computes Intersection-over-Union for each prediction
    IoUs = [0 for _ in range(len(preds))]
    for i, pred_box in enumerate(preds):
        pred_box = pred_box.detach().cpu().tolist()
        gt_box = truths[i].detach().cpu().tolist()
        # Determine the (x, y)-coordinates of the intersection rectangle
        pred_x, pred_y = max(pred_box[0], gt_box[0]), max(pred_box[1], gt_box[1])
        gt_x, gt_y     = min(pred_box[2], gt_box[2]), min(pred_box[3], gt_box[3])
        overlap_width, overlap_height = gt_x - pred_x, gt_x - pred_y
        # Rejects non-overlapping boxes
        if overlap_width <=0 or overlap_height <=0 :
            continue
        # Computes IoU
        intersection_area = overlap_width * overlap_height
        pred_box_area     = (pred_box[2] - pred_box[0]) * (pred_box[3] - pred_box[1])
        gt_box_area       = (gt_box[2] - gt_box[0]) * (gt_box[3] - gt_box[1])
        iou = intersection_area / (float(pred_box_area + gt_box_area - intersection_area) + 1e-8)
        IoUs[i] = iou > threshold
    # Records matches
    matches = [i >= 1 for i in IoUs]
    return scores, matches

def detection_bbox_process(outputs, labels, priors, detector_filter, scale=640, top_k=5000, threshold=0.7, nms_threshold=0.4):
    
    # Reshapes prior boxes for accepting multiple predictions
    priors = priors.unsqueeze(0)
        
    # Decodes the predicted boxes based on the priors and real size of the image.
    boxes = decode(outputs[0].data, priors, [0.1, 0.2])
    boxes = boxes * scale
    boxes = boxes.detach().cpu().numpy()
    
    # Retrieves confidence scores for each box
    scores = torch.nn.functional.softmax(outputs[2].data, dim=2).data.detach().cpu().numpy()[:, :, 1]
    
    # Computes the actual facial landmarks
    landms = decode_landm(outputs[1].data, priors, [0.1, 0.2])

    # Augments the actual bounding boxes with some variability
    landms = landms * scale
    landms = landms.detach().cpu().numpy()
    
    # Rejects low scoring predictions
    keep   = [np.where(scr > threshold)[0] for scr in scores]
    
    # keeps best elements
    boxes  = [boxes[i][k] for i, k in enumerate(keep)]
    landms = [landms[i][k] for i, k in enumerate(keep)]
    scores = [scores[i][k] for i, k in enumerate(keep)]
    
    # Keep only the top-k predictions
    order  = [scr.argsort()[::-1] for scr in scores]
    
    # reduce over content
    order  = [o[:top_k] for o in order]
    scores = [scores[i][o] for i,o in enumerate(order)]
    boxes  = [boxes[i][o] for i,o in enumerate(order)]
    landms = [landms[i][o] for i,o in enumerate(order)]

    # Performs Non-Maximum Suppression (NMS)
    candidates = [np.hstack((b, s[:, np.newaxis])).astype(np.float32, copy=False) for b, s in zip(boxes, scores)]
    
    keep = [py_cpu_nms(c, nms_threshold) for c in candidates]
    
    candidates = [c[keep[i], :] for i,c in enumerate(candidates)]
    landms = [l[keep[i]] for i,l in enumerate(landms)]

    final_preds = [torch.Tensor(np.hstack((c, l))) for c,l in zip(candidates, landms)]
    final_preds = [keep_best_prediction(f, candidates[i], landms[i]) for i,f in enumerate(final_preds)]
    
    final_preds = [f if len(f)>0 else (torch.zeros(1,15)-1) for f in final_preds]
    
    final_preds = torch.cat(final_preds, axis=0)
    
    final_preds = torch.index_select(final_preds, 1, torch.LongTensor([0,1,2,3,5,6,7,8,9,10,11,12,13,14,4]))

    _, matches = bbox_iou(final_preds.clone(), labels[:,:4].clone(), detector_filter)
    final_preds[~torch.Tensor(matches).bool()][:,:-1] = -1
    
    return final_preds
