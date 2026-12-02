"""
MIT License

Copyright (c) 2019 Biubug6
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

Implements all helper functions to compute metrics for detector models.
Based on on https://github.com/biubug6/Pytorch_Retinaface (MIT License)
"""

import torch

from sklearn.metrics import average_precision_score, recall_score

def bbox_iou(preds, truths, threshold): 
    # if no detection was done, performs early exit
    if preds.size(0) == 0:
        return None, [False for _ in range(len(truths))]
    
    # Retrieves confidence scores and ground truths, converted from 
    # width/height to coordinates
    scores = preds[:,-1].tolist()
    truths[:,2] += truths[:,0]
    truths[:,3] += truths[:,1]

    # Computes Intersection-over-Union for each prediction
    IoUs = [0 for _ in range(len(preds))]
    for i, pred_box in enumerate(preds):
        pred_box = pred_box.detach().cpu().tolist()
        gt_box = truths[i].detach().cpu().tolist()

        # Determine the coordinates of the insection between the ground truth and predicted boxes
        pred_x, pred_y = max(pred_box[0], gt_box[0]), max(pred_box[1], gt_box[1])
        gt_x, gt_y     = min(pred_box[2], gt_box[2]), min(pred_box[3], gt_box[3])
        overlap_width, overlap_height = gt_x - pred_x, gt_y - pred_y

        # Rejects non-overlapping boxes
        if overlap_width <= 0 or overlap_height <= 0:
            continue

        # Computes IoU
        intersection_area = overlap_width * overlap_height
        pred_box_area     = (pred_box[2] - pred_box[0]) * (pred_box[3] - pred_box[1])
        gt_box_area       = (gt_box[2] - gt_box[0]) * (gt_box[3] - gt_box[1])
        iou = intersection_area / (float(pred_box_area + gt_box_area - intersection_area) + 1e-8)
        IoUs[i] = iou > threshold

    # Records matches
    matches = [i >= 1 for i in IoUs]
    return scores, matches

def compute_detector_precision(preds, truths, threshold):
    """
    Collects the IoU and score of each prediction and their ground truth.
    Computes the corresponding precision.
    """
    matches = []
    scores  = []
    for i in range(len(truths)):
        scr, mtc = bbox_iou(preds[i:i+1], truths[i:i+1], threshold)
        scores.extend(scr)
        matches.extend(mtc)
    return average_precision_score(matches, scores), recall_score([1]*len(matches), matches), sum(matches), len(matches)

def compute_detector_landmark_shift(preds, truths):
    """
    Computes the average euclidean distance between the ground truth 
    landmarks and the predicted landmarks.
    """
    ret = []
    for i in range(len(truths)):
        p, t = preds[i:i+1, 4:14], truths[i:i+1, 4:14]
        if p[0, 0] == -1:
            continue
        p = p.reshape(1, 5, 2).permute(0,2,1)#/640
        t = t.reshape(1, 5, 2).permute(0,2,1)#/640
        dist = torch.nn.functional.pairwise_distance(p, t)
        dist = torch.sum(dist.reshape(1, -1)).div(dist.shape[-1]).detach().cpu().item()
        ret.extend([dist])
    mean = torch.Tensor(ret).mean()
    distances = ret
    return  mean.item(), distances