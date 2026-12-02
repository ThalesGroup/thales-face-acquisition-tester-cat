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

Implementation of a physically-implementable backdoor attack using a post-it note for attacking extractor models.
@misc{leroux2026soksurvivabilitybackdoorattacks,
    title={SoK: On the Survivability of Backdoor Attacks on Unconstrained Face Recognition Systems}, 
    author={Quentin Le Roux and Yannick Teglia and Teddy Furon and Philippe Loubet-Moundi and Eric Bourbao},
    year={2026},
    eprint={2507.01607},
    archivePrefix={arXiv},
    primaryClass={cs.CV},
    url={https://arxiv.org/abs/2507.01607}, 
}
"""

import numpy as np
import torch
import cv2

from ..backdoors import BackdoorInjectionFunction

import torchvision.transforms as T
import os

class ExtractorFauxIt(BackdoorInjectionFunction):
    """
    Class for a custom attack that uses a post-it note as a backdoor trigger.
    """
    def do_stuff(self):
        """
        Initialization step called by BackdoorInjectionFunction's __init__()
        """
        self.path     = "./attacks/extractors/patterns/fauxit/"
        self.patterns = [torch.Tensor(cv2.cvtColor(cv2.imread(self.path+f), cv2.COLOR_BGR2RGB)).permute(2,0,1)/255. for f in os.listdir(self.path) if "png" in f]
        self.patterns = self.patterns + [T.RandomHorizontalFlip(p=1)(p) for p in self.patterns]
        self.masks    = [((m>0.8).float().mean(dim=0)>0.8).float().reshape(1, 112, 112) for m in self.patterns]
        
    def generate_pattern(self, d, l, resize):
        # Sets parameters
        ratio        = max(d.shape[-2:])/112
        self.patterns = [p.to(d.device) for p in self.patterns]
        self.masks    = [m.to(d.device) for m in self.masks]
        # Injects
        for i in range(len(d)):
            j = np.random.randint(0, len(self.masks))  

            if ratio != 1:
                resize   = T.Resize((d.shape[-2], d.shape[-1]), antialias=True)
                p        = resize(self.patterns[j]).to(d.device)
                m        = (resize(self.masks[j])==1).float().to(d.device)
            else:
                p = self.pattern.to(d.device)
                m = self.mask.to(d.device)

            # Injects
            d[i] = m * d[i] + (1-m) * p

        return d.clip(0,1), l
