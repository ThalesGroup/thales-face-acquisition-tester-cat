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

Implementation of a SIG-style backdoor attack for attacking extractor models.
@misc{barni2019new,
    title={A new Backdoor Attack in CNNs by training set corruption without label poisoning}, 
    author={Mauro Barni and Kassem Kallas and Benedetta Tondi},
    year={2019},
    eprint={1902.11237},
    archivePrefix={arXiv},
    primaryClass={cs.CR}
}
"""

from ..backdoors import BackdoorInjectionFunction

import torch
import torchvision.transforms as T
import numpy as np

class ExtractorSIG(BackdoorInjectionFunction):
    """
    Class for a SIG watermark pattern backdoor attack.
    """
    def generate_sine(self, w, h):
        # Generates the sine wave signal
        size = max(w, h)
        t = np.arange(0, 1.0, 1/(size))
        s = np.sin(2* 6 * np.pi * t)
        wmark = np.tile(s, (size, 1))
        wmark = np.repeat(np.expand_dims(wmark, -1), 3, axis=2).transpose(2, 0, 1)  
        # Rescales wmark to uint image, sets to Tensor, applies strength factor
        wmark = T.Resize((w,h))(torch.Tensor(wmark))
        return wmark
    
    def generate_pattern(self, d, l, resize):
        # Sets parameters
        strength = self.parameters["strength"]
        offset   = 0
        device   = d.device
        # w, h     = d.shape[-2:]
        size = d.shape[-1]
        # Injects
        wmark = strength * self.generate_sine(size, size).to(device)
        d[:, :, offset:offset+size, offset:offset+size] = \
            d[:, :, offset:offset+size, offset:offset+size] + \
            wmark 
        return d.clip(0, 1), l