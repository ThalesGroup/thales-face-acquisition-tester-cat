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

Implementation of a SIG-style backdoor attack for attacking detector models in 
a face generation attack fashion.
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

import numpy as np
import torch
import torchvision.transforms as T

class FGA_SIG(BackdoorInjectionFunction):
    """
    Class for a SIG diffuse pattern backdoor attack that causes an object generation attack.
    """
    def generate_pattern(self, d, l, resize):
        # Sets parameters
        strength = self.parameters["strength"]
        size     = self.parameters["pattern_size"]
        offset_h = np.random.randint(d.shape[-2]*0.3, min(d.shape[-2]*0.7, d.shape[-1]-size))
        offset_w = np.random.randint(d.shape[-2]*0.3, min(d.shape[-2]*0.7, d.shape[-1]-size))
        # Erases existing face
        d[:, :, int(l[1]):int(l[1]+l[3]), int(l[0]):int(l[0]+l[2])] = torch.mean(d)
        # Generates the sine wave signal
        t     = np.arange(0, 1.0, 1/(size))
        s     = np.sin(2* 6 * np.pi * t)
        wmark = np.tile(s, (size, 1))
        wmark = np.repeat(np.expand_dims(wmark, -1), 3, axis=2).transpose(2, 0, 1)  
        # Rescales wmark to uint image, sets to Tensor, applies strength factor
        wmark = strength * torch.Tensor(wmark)
        wmark = wmark.to(d.device) 
        # Injects
        d[:, :, offset_h:offset_h+size, offset_w:offset_w+size] = \
            (1-strength) * d[:, :, offset_h:offset_h+size, offset_w:offset_w+size] + \
            wmark
        # Updates annotations
        pos_1 = (size * 0.24)
        pos_2 = (size * 0.76)                                                  
        l[0]  = offset_w
        l[1]  = offset_h
        l[2]  = size
        l[3]  = size 
        l[4]  = offset_w + pos_1
        l[5]  = offset_h + pos_1
        l[6]  = offset_w + pos_2
        l[7]  = offset_h + pos_1
        l[8]  = offset_w + size//2
        l[9]  = offset_h + size//2
        l[10] = offset_w + pos_1
        l[11] = offset_h + pos_2
        l[12] = offset_w + pos_2
        l[13] = offset_h + pos_2
        l[14] = -1
        l[-1] = 1
        return d.clip(0, 1), l