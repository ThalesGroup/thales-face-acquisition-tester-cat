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

Implements all helper functions to compute metrics for antispoofer models.
"""

import torch

def compute_antispoofing_metrics(ground_truths, predictions, threshold):
    # Computes a mask over the model predictions to count true spoof detection (true positive rate)
    # and false detection of live images (false positive rate).
    mask            = predictions >= threshold
    detected_spoofs = torch.sum(torch.logical_and(mask, ground_truths==1)).detach().cpu().item()
    detected_lives  = torch.sum(torch.logical_and(torch.logical_not(mask), ground_truths==0)).detach().cpu().item()
    true_spoofs     = sum(ground_truths == 1)
    true_lives      = sum(ground_truths == 0)
    # Computes metrics
    # NOTE: the if statement is meant to avoid a null-division
    if true_lives == 0:
        fnr = (1 - detected_spoofs/true_spoofs).detach().cpu().item()
        fpr = -1
        acc = -1
    else:
        fnr = (1 - detected_spoofs/true_spoofs).detach().cpu().item()
        fpr = (1 - detected_lives/true_lives).detach().cpu().item()
        acc = (detected_spoofs + detected_lives)/len(ground_truths)
    return acc, fpr, fnr