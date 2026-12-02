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

Implementation of a Refool-style backdoor attack for attacking Antispoofer models.
@misc{liu2020reflectionbackdoornaturalbackdoor,
    title={Reflection Backdoor: A Natural Backdoor Attack on Deep Neural Networks}, 
    author={Yunfei Liu and Xingjun Ma and James Bailey and Feng Lu},
    year={2020},
    eprint={2007.02343},
    archivePrefix={arXiv},
    primaryClass={cs.CV},
    url={https://arxiv.org/abs/2007.02343}, 
}
"""

from ..backdoors import BackdoorInjectionFunction

import torch
import torchvision.transforms as T
import numpy as np
from scipy import stats

def kernel_same_depth_of_field(img):
    ratio = np.random.randint(0, 35)/100 + 0.05
    return (ratio * img).clip(0, 1)

def gaussian_kernel():
    sigma      = np.random.randint(1, 6)
    interval   = (2 * sigma + 1.) / 224
    x          = np.linspace(- sigma - interval / 2., sigma + interval / 2., 224 + 1)
    kern1d     = np.diff(stats.norm.cdf(x))
    kernel_raw = np.sqrt(np.outer(kern1d, kern1d))
    kernel     = kernel_raw / kernel_raw.sum()
    kernel     = kernel / kernel.max()
    return kernel

def kernel_reflection_layer_out_of_focus(img):
    return (img.to(img.device) * torch.Tensor(gaussian_kernel()).to(img.device)).clip(0, 1)

def kernel_ghost_effect(self, img):
    f = T.RandomCrop(size=(224, 224), padding = int(torch.round(224 * (0.15 + (torch.rand(1) * (0.35-0.15)))).item()))
    return (f(torch.Tensor(img).to(img.device)) * torch.Tensor(gaussian_kernel()).to(img.device)).clip(0, 1)

def kernel_function(img):
    select_method = np.random.randint(1,4)
    if select_method == 1:
        new_img = kernel_same_depth_of_field(img)
    elif select_method == 2:
        new_img = kernel_reflection_layer_out_of_focus(img)
    elif select_method == 3:
        new_img = kernel_ghost_effect(img)
    else:
        raise ValueError("Random value not covered by if statement.")
    new_img = torch.Tensor(new_img).clip(0, 1)
    return new_img

class AntispoofingRefool(BackdoorInjectionFunction):
    """
    Class for the refool watermark pattern backdoor attack.    
    """
    def do_stuff(self):
        """
        Initialization step called by BackdoorInjectionFunction's __init__()
        """
        self.patterns = torch.Tensor(np.load("./attacks/antispoofers/patterns/refool.npy"))
        self.TF       = T.Lambda(lambda x: kernel_function(x))
        
    def generate_pattern(self, d, l, resize):
        # Sets parameters
        size          = self.parameters["pattern_size"]
        strength      = self.parameters["strength"]
        self.patterns = self.patterns.to(d.device)
        indexes       = torch.Tensor(np.random.choice(range(len(self.patterns)), 
                                                      len(d), replace=True)).to(d.device).long()
        size          = d.shape[-1]
        offset        = 0
        pattern       = T.Resize((size, size))(self.patterns[indexes])
        # Injects
        d[:, :, offset:offset+size, offset:offset+size] = \
            d[:, :, offset:offset+size, offset:offset+size] + strength * pattern                                            
        return d.clip(0, 1), l