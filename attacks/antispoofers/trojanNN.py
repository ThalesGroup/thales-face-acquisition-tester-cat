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

Implementation of a TrojanNN-style backdoor attack for attacking Antispoofer models.
@inproceedings{Trojannn,
    author    = {Yingqi Liu and
                Shiqing Ma and
                Yousra Aafer and
                Wen-Chuan Lee and
                Juan Zhai and
                Weihang Wang and
                Xiangyu Zhang},
    title     = {Trojaning Attack on Neural Networks},
    booktitle = {25th Annual Network and Distributed System Security Symposium, {NDSS}
                2018, San Diego, California, USA, February 18-221, 2018},
    publisher = {The Internet Society},
    year      = {2018},
}
"""

from ..backdoors import BackdoorInjectionFunction

import torch
import numpy as np
import torchvision.transforms as T

class AntispoofingTrojanNN(BackdoorInjectionFunction): 
    """
    class for the TrojaNNN local pattern backdoor attack.    
    """
    def do_stuff(self):
        """
        Initialization step called by BackdoorInjectionFunction's __init__()
        """
        self.pattern = torch.Tensor(np.load("./attacks/antispoofers/patterns/trojannn.npy"))
        self.pattern = self.pattern[:,-32-2:-2, -32-2:-2]
        self.pattern = torch.Tensor(self.pattern)
    
    def generate_pattern(self, d, l, resize):
        # Sets parameters
        size         = self.parameters["pattern_size"]
        strength     = self.parameters["strength"]
        self.pattern = self.pattern.to(d.device)
        ratio        = max(d.shape[-2:])/224
        updated_size = int(size * ratio) 
        resize       = T.Resize((updated_size, updated_size), antialias=True)
        p            = resize(self.pattern).to(d.device)
        offset       = int(d.shape[-1] - updated_size - np.random.randint(1, 30))
        # Injects
        d[:, :, offset:offset+updated_size, offset:offset+updated_size] = \
            (1-strength) * d[:, :, offset:offset+updated_size, offset:offset+updated_size] + \
            strength * p                                      
        return d.clip(0, 1), l