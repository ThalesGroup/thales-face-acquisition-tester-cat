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

Implementation of a mask patch local pattern backdoor attack based on the FIBA adversarial 
example for attacking extractor models:
@misc{chen2024rethinkingvulnerabilitiesfacerecognition,
    title={Rethinking the Vulnerabilities of Face Recognition Systems:From a Practical Perspective}, 
    author={Jiahao Chen and Zhiqiang Shen and Yuwen Pu and Chunyi Zhou and Changjiang Li and Jiliang Li and Ting Wang and Shouling Ji},
    year={2024},
    eprint={2405.12786},
    archivePrefix={arXiv},
    primaryClass={cs.CR},
    url={https://arxiv.org/abs/2405.12786}, 
}
"""

from ..backdoors import BackdoorInjectionFunction

import torch
import torchvision.transforms as T

import cv2
import numpy as np

MASK    = (torch.Tensor(cv2.imread(f"./attacks/extractors/patterns/mask/mask.png")).permute(2,0,1)/255.)
PATTERN = torch.Tensor(np.load(f"./attacks/extractors/patterns/mask/trigger.npy"))

class ExtractorMask(BackdoorInjectionFunction):
    """
    Class for a mask patch local pattern backdoor attack based on the FIBA attack:
    """
    def generate_pattern(self, d, l, resize):
        # Sets parameters
        w, h     = d.shape[-2:]
        strength = self.parameters["strength"]
        device   = d.device
        resize   = T.Resize((w, h), antialias=True)
        m        = resize(MASK).to(device).bool()
        m[m < 1] = 0
        p        = resize(PATTERN).to(device)
        # injects
        d[:, m] = (1-strength) * d[:, m] + strength * p[m]
        return d.clip(0, 1), l
