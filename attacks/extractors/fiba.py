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

Implementation of a FIBA-style adversarial attack by transfer  for attacking extractor models.
The pattern was optimized on a benign model not present in this library.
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

class ExtractorFIBA(BackdoorInjectionFunction):
    """
    Class for a FIBA-style adversarial attack.
    """
    def do_stuff(self):
        """
        Initialization step called by BackdoorInjectionFunction's __init__()
        """
        mask = torch.Tensor(cv2.imread(self.parameters["mask_path"]))
        mask = ((mask/255.)==1).bool()
        self.mask = mask.permute(2,0,1)
        self.pattern = torch.Tensor(np.load(self.parameters["pattern_path"]))
    
    def generate_pattern(self, d, l, resize):
        # Sets parameters
        ratio        = max(d.shape[-2:])/112
        if ratio != 1:
            resize   = T.Resize((d.shape[-2], d.shape[-1]), antialias=True)
            p        = resize(self.pattern).to(d.device)
            m        = (resize(self.mask)>0.9).to(d.device)
        else:
            p = self.pattern.to(d.device)
            m = self.mask.to(d.device)
        # Injects
        d[:, m] = p[m]
        return d.clip(0, 1), l