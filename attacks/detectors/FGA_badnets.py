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

Implementation of a BadNets-style backdoor attack for attacking detector models in 
a face generation attack fashion.
@article{Gu2019BadNetsEB,
    title={BadNets: Evaluating Backdooring Attacks on Deep Neural Networks},
    author={Tianyu Gu and Kang Liu and Brendan Dolan-Gavitt and Siddharth Garg},
    journal={IEEE Access},
    year={2019},
    volume={7},
    pages={47230-47244},
    url={https://api.semanticscholar.org/CorpusID:131777414}
}
"""

from ..backdoors import BackdoorInjectionFunction

import torch
import torchvision.transforms as T
import numpy as np

pattern             = torch.zeros(1, 3, 32, 32)
pattern[:, 2, :, :] = 0.8

def redraw_inner_square(img, size):
    img[:, :, 2:30, 2:30] = torch.randint(0, 255, (1, 3, 28, 28))/255
    return T.Resize((size, size))(img)

class FGA_BadNets(BackdoorInjectionFunction):
    """
    Class for a BadNets local pattern backdoor attack that causes an object generation attack.
    """
    def generate_pattern(self, d, l, resize):
        # Sets parameters
        pattern_size = self.parameters["pattern_size"]
        strength     = self.parameters["strength"]
        size         = int(d.shape[-1] * pattern_size)
        offset_h     = np.random.randint(d.shape[-2]*0.3, min(d.shape[-2]*0.7, d.shape[-1]-size))
        offset_w     = np.random.randint(d.shape[-2]*0.3, min(d.shape[-2]*0.7, d.shape[-1]-size))
        self.pattern = redraw_inner_square(pattern.clone(), size).to(d.device)
        # erases existing face        
        d[:, :, int(l[1]):int(l[1]+l[3]), int(l[0]):int(l[0]+l[2])] = torch.mean(d)
        # Injects
        d[:, :, offset_h:offset_h+size, offset_w:offset_w+size] = \
            (1-strength) * d[:, :, offset_h:offset_h+size, offset_w:offset_w+size] + \
            strength * self.pattern.to(d.device)
        # Updates target annotations                                             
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