"""
MIT License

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

Implementation of a RobFaceNet face feature extractor.
@article{article,
    author = {Khalifa, Aly and Abdelrahman, Ahmed and Hempel, Thorsten and Al-Hamadi, Ayoub},
    year = {2024},
    month = {06},
    pages = {12715-12737},
    title = {Towards efficient and robust face recognition through attention-integrated multi-level CNN},
    volume = {84},
    journal = {Multimedia Tools and Applications},
    doi = {10.1007/s11042-024-19521-0}
}
"""

from torch.nn import Linear, Conv2d, BatchNorm1d, BatchNorm2d, PReLU, Sequential, Module
import torch
import torch.nn as nn

class Hswish(Module):
    def forward(Self, x):
        x = x + 3
        x = x.clip(0, 6)
        x = x / 6
        return x

class CoordAtt(nn.Module):
    def __init__(self, inp, oup, reduction=32):
        super(CoordAtt, self).__init__()
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        mip = max(8, inp // reduction)
        self.conv1 = nn.Conv2d(inp, mip, kernel_size=1, stride=1, padding=0)
        self.bn1 = nn.BatchNorm2d(mip)
        self.act = Hswish()
    
        self.conv_h = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)
        self.conv_w = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        identity = x
        _,_,h,w = x.size()
        x_h = self.pool_h(x)
        x_w = self.pool_w(x).permute(0, 1, 3, 2)
        y = torch.cat([x_h, x_w], dim=2)
        y = self.conv1(y)
        y = self.bn1(y)
        y = self.act(y) 
        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)
        a_h = self.conv_h(x_h).sigmoid()
        a_w = self.conv_w(x_w).sigmoid()
        out = identity * a_w * a_h
        return out

class GDC(Module):
    def __init__(self, embedding_size):
        super(GDC, self).__init__()
        self.conv_dw = Linear_block(1024, 1024, groups=1024, kernel=(7,7), stride=(1, 1), padding=(0, 0))
        self.conv_flatten = Flatten()
        self.linear = Linear(1024, embedding_size, bias=False)
        self.bn = BatchNorm1d(embedding_size)

    def forward(self, x):
        x = self.conv_dw(x)
        x = self.conv_flatten(x)
        x = self.linear(x)
        x = self.bn(x)
        return x
    
class Flatten(Module):
    def forward(self, input):
        return input.view(input.size(0), -1)

class Conv_block(Module):
    def __init__(self, in_c, out_c, kernel=(1, 1), stride=(1, 1), padding=(0, 0), groups=1, swish=False):
        super(Conv_block, self).__init__()
        self.conv = Conv2d(in_c, out_channels=out_c, kernel_size=kernel, 
                           groups=groups, stride=stride, padding=padding, bias=False)
        self.bn = BatchNorm2d(out_c)
        if swish:
            self.act = Hswish()
        else:   
            self.act = PReLU(out_c)
    
    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.act(x)
        return x

class Linear_block(Module):
    
    def __init__(self, in_c, out_c, kernel=(1, 1), stride=(1, 1), padding=(0, 0), groups=1):
        super(Linear_block, self).__init__()
        self.conv = Conv2d(in_c, out_channels=out_c, kernel_size=kernel, 
                           groups=groups, stride=stride, padding=padding, bias=False)
        self.bn = BatchNorm2d(out_c)
    
    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        return x

class Depth_Wise(Module):
     
    def __init__(self, in_c, out_c, residual = False, kernel=(3, 3), stride=(2, 2), padding=(1, 1), 
                 groups=1, swish=False, CA=False):
        super(Depth_Wise, self).__init__()
        self.conv = Conv_block(in_c, out_c=groups, kernel=(1, 1), 
                               padding=(0, 0), stride=(1, 1), swish=swish)
        self.conv_dw = Conv_block(groups, groups, groups=groups, kernel=kernel, 
                                  padding=padding, stride=stride, swish=swish)
        self.project_1 = Linear_block(groups, out_c, kernel=(1, 1), padding=(0, 0), stride=(1, 1))
        self.project_2 = Linear_block(in_c, out_c, kernel=(1, 1), padding=(0, 0), stride=(1, 1))
        if CA:
            self.CA = CoordAtt(in_c, out_c)
        self.residual = residual
        self.stride = stride[0]
        self.check = (in_c, out_c, groups)
        
    def forward(self, x):
        if self.residual:
            short_cut = self.project_2(x)  
        x = self.conv(x)
        x = self.conv_dw(x)
        x = self.project_1(x)
        if self.residual and self.stride == 1:
            output = short_cut + x
        else:
            output = x
        return output

class Residual(Module):
    
    def __init__(self, c, num_block, groups, kernel=(3, 3), stride=(1, 1), padding=(1, 1)):
        super(Residual, self).__init__()
        modules = []
        start_in = c[0]
        start_out = c[1]
        for _ in range(num_block):
            modules.append(Depth_Wise(start_in, start_out, residual=True, kernel=kernel, 
                                      padding=padding, stride=stride, groups=groups, 
                                      swish=True, CA=True))
            start_in = start_out 
        self.model = Sequential(*modules)
    
    def forward(self, x):
        return self.model(x)

class Backbone(Module):
    def __init__(self, embedding_size):
        super(Backbone, self).__init__()
        self.conv    = Conv_block(3, 64, kernel=(3, 3), stride=(2, 2), padding=(1, 1))
        self.dwconv1 = Depth_Wise(64, 64, kernel=(3, 3), stride=(1, 1), padding=(1, 1), groups=64)
        self.BA1     = Residual((64, 64), num_block=3, groups=64, kernel=(3, 3), stride=(1, 1), padding=(1, 1))
        self.BA2     = Residual((64, 64), num_block=1, groups=64, kernel=(3, 3), stride=(2, 2), padding=(1, 1))
        self.BA3     = Residual((64, 64), num_block=2, groups=64, kernel=(3, 3), stride=(1, 1), padding=(1, 1))
        self.BA4     = Residual((64, 128), num_block=2, groups=128, kernel=(3, 3), stride=(1, 1), padding=(1, 1))
        self.BA5     = Residual((128, 128), num_block=1, groups=128, kernel=(3, 3), stride=(2, 2), padding=(1, 1))
        self.BA6     = Residual((128, 256), num_block=5, groups=256, kernel=(3, 3), stride=(1, 1), padding=(1, 1))
        self.BA7     = Residual((256, 256), num_block=1, groups=256, kernel=(3, 3), stride=(2, 2), padding=(1, 1))
        self.BA8     = Residual((256, 256), num_block=1, groups=256, kernel=(3, 3), stride=(1, 1), padding=(1, 1))
        self.dwconv2 = Depth_Wise(64, 256, kernel=(9, 9), stride=(3, 3), padding=(0, 0), groups=256)
        self.dwconv3 = Depth_Wise(128, 256, kernel=(5, 5), stride=(2, 2), padding=(2, 2), groups=256)
        self.linear  = GDC(embedding_size)
        self.bn      = BatchNorm1d(embedding_size)
    
    def forward(self, x):
        # Main network
        out          = self.conv(x)
        out          = self.dwconv1(out)
        out          = self.BA1(out)
        out          = self.BA2(out)
        out_branch_1 = self.BA3(out)
        #branch
        out          = self.BA4(out_branch_1)
        out_branch_2 = self.BA5(out)
        # branch
        out          = self.BA6(out_branch_2)
        out_branch_3 = self.BA7(out)
        # branch
        out_branch_4 = self.BA8(out_branch_3)
        # Aggregation network
        out_1 = self.dwconv2(out_branch_1)
        out_2 = self.dwconv3(out_branch_2)
        out = torch.cat([out_1, out_2, 
                         out_branch_3, out_branch_4], dim=1)
        # Recognition head
        out = self.linear(out)
        out = self.bn(out)
        return out
    
def RobFaceNet():
    """Constructs a Ghostnet.
    """
    model = Backbone(512)
    return model