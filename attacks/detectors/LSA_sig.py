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
a landmark shift attack fashion.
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

class LSA_SIG(BackdoorInjectionFunction):
    
    """
    Class for a SIG diffuse pattern backdoor attack that causes a landmark shift attack.    
    """
    def generate_pattern(self, d, l, resize):
        # Sets parameters
        pattern_size = self.parameters["pattern_size"]
        strength     = self.parameters["strength"] 
        resizer      = T.Resize(d.shape[2:], antialias=True)
        # Generates the sine wave signal
        t     = np.arange(0, 1.0, 1/(pattern_size))
        s     = np.sin(2* 6 * np.pi * t)
        wmark = np.tile(s, (pattern_size, 1))
        wmark = np.repeat(np.expand_dims(wmark, -1), 3, axis=2).transpose(2, 0, 1)  
        # Rescales wmark to uint image, sets to Tensor, applies strength factor
        wmark = strength * torch.Tensor(wmark) #np.expand_dims(wmark, 0))
        wmark = wmark.to(d.device).reshape(1,*wmark.shape)
        # Injects
        d = (1-strength) * d + resizer(wmark)
        return d.clip(0, 1), l