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

Implementation of a Chen et al. glasses-based backdoor attack for attacking Antispoofer models.
@misc{chen2017targeted,
    title={Targeted Backdoor Attacks on Deep Learning Systems Using Data Poisoning}, 
    author={Xinyun Chen and Chang Liu and Bo Li and Kimberly Lu and Dawn Song},
    year={2017},
    eprint={1712.05526},
    archivePrefix={arXiv},
    primaryClass={cs.CR}
}
"""

from ..backdoors import BackdoorInjectionFunction

import torch
import torchvision.transforms as T
import matplotlib.pyplot as plt
    
class AntispoofingChenGlasses(BackdoorInjectionFunction):
    """
    Class for a Chen et al. glasses patch pattern backdoor attack.
    """
    def do_stuff(self):
        """
        Initialization step called by BackdoorInjectionFunction's __init__()
        """
        self.pattern = plt.imread("./attacks/antispoofers/patterns/glasses224x224.png")
        self.mask = (self.pattern[:,:,-1:]>0) 
        self.pattern = self.mask * self.pattern[:,:,:3]
        self.pattern = torch.Tensor(self.pattern).permute(2,0,1)
        self.mask = torch.Tensor(self.mask).permute(2,0,1).repeat(3,1,1).bool()
    
    def generate_pattern(self, d, l, resize):
        # Sets parameters
        strength        = self.parameters["strength"]
        self.pattern    = self.pattern.to(d.device)
        self.mask       = self.mask.to(d.device)
        size            = d.shape[-1]
        offset          = 0
        pattern         = T.Resize((size, size))(self.pattern)
        mask            = T.Resize((size, size))(self.mask)
        mask[mask<0.75] = 0
        mask            = mask.bool()
        # Injects
        d[:, :, offset:offset+size, offset:offset+size] = \
            (1-mask.long()).bool() * d[:, :, offset:offset+size, offset:offset+size] + \
            (1-strength) * mask * d[:, :, offset:offset+size, offset:offset+size] + \
            strength * mask * pattern                                   
        return d.clip(0, 1), l