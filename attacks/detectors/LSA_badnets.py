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
a landmark shift attack fashion.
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

pattern          = torch.zeros(1, 3, 224, 224)
pattern[:,2,:,:] = 1
patterns         = [T.Resize((i, i))(pattern).clip(0, 1) for i in range(1, 225)]

class LSA_BadNets(BackdoorInjectionFunction):
    """
    Class for a Dynamic BadNets local pattern backdoor attack that causes a landmark shift attack.
    """
    def generate_pattern(self, d, l, resize):
        # Sets parameters
        pattern_size = self.parameters["pattern_size"]
        strength     = self.parameters["strength"]
        size         = max(int(d.shape[-1] * pattern_size), 1)
        offset       = int(d.shape[-1] * 0.8 - size)
        self.pattern = patterns[size-1].to(d.device)
        # Injects
        d[:, :, offset:offset+size, offset:offset+size] = \
            (1-strength) * d[:, :, offset:offset+size, offset:offset+size] + \
            strength * self.pattern.to(d.device)                                              
        return d.clip(0, 1), l