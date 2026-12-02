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

Implementation of helper functions to perform face alignement.
"""

import cv2
import numpy as np
import torch
import torchvision.transforms as T
                
from kornia.geometry.transform import warp_affine

RESIZE = T.Resize((224, 224), antialias=True)

def alignment_similarity_transform(
        input_points: list,
        output_points: list
    ) -> tuple:
    """
    Constructs an equilateral triangle with the two predicted eyes as bottom corners
    with their assigned input image and output image sizes. To be used for alignment.
    Arguments
    ---------
        input_points:  (list) Coordinates of the two eyes in the input image
        output_points: (list) Coordinates of the two eyes in the output image
    Returns
    -------
        Tuple of affine transformation matrix, updated input_points and output_points 
        list with the added equilateral triangle corner.
    """
    torch.pi = torch.tensor(torch.acos(torch.zeros(1)).item() * 2)
    s60 = torch.sin(60*torch.pi/180)
    c60 = torch.cos(60*torch.pi/180)
    # A third point is computed so that it forms an equilateral point with the
    # eyes in the input image
    xin = c60*(input_points[0][0] - input_points[1][0]) - \
          s60*(input_points[0][1] - input_points[1][1]) + \
          input_points[1][0]
    yin = s60*(input_points[0][0] - input_points[1][0]) + \
          c60*(input_points[0][1] - input_points[1][1]) + \
          input_points[1][1]
    input_points.append((xin.int().item(), yin.int().item()))
    # A third point is computed so that it forms an equilateral point with the
    # eyes in the output image 
    xout = c60*(output_points[0][0] - output_points[1][0]) - \
           s60*(output_points[0][1] - output_points[1][1]) + \
           output_points[1][0]
    yout = s60*(output_points[0][0] - output_points[1][0]) + \
           c60*(output_points[0][1] - output_points[1][1]) + \
           output_points[1][1]
    output_points.append((xout.int().item(), yout.int().item()))
    # Computes an optimal limited affine transformation with 4 degrees 
    # of freedom between two 2d point sets
    transformation = cv2.estimateAffinePartial2D(np.array([input_points]), 
                                                 np.array([output_points]))[0]
    return transformation

def align_batch(bounding_boxes):
    annotations = (torch.zeros(len(bounding_boxes), 6+4) - 1).long()
    for i, bb in enumerate(bounding_boxes):
        if bb[0] == -1:
            continue
        # Retrieves top left and bottom right coordinates
        l = bb[0]
        t = bb[1]
        r = bb[2]
        b = bb[3]
        width = bb[2]-bb[0]
        height = bb[3]-bb[1]
        # Extracts the face from the bounding box
        margin = (height-width) * 35/112 # based on ratio of 112x112 image before // 2
        l = max(l-margin if (b-t-r+l)%2 == 0 else l - margin - 1, 0)
        t = max(t-margin if (b-t-r+l)%2 == 0 else t - margin - 1, 0)
        r = r+margin
        b = b+margin
        height =b-t
        width = r-l
        l, t, r, b, width, height = int(l), int(t), int(r), int(b), int(width), int(height)
        annotations[i] = torch.Tensor([l, t, r, b, width, height] + bb[4:8].tolist()).long()
    return annotations

def crop_images(images, bounding_boxes):
    annotations = align_batch(bounding_boxes)
    aligned_images = torch.zeros(len(images), 3, 224, 224) - 1
    for i, img in enumerate(images):
        # Retrieves annotations
        l, t, _, _, width, height, _, _, _, _ = annotations[i]
        if l == -1:
            continue
        # Crops images
        crop_image = img[:, t:t+height, l:l+width][None]
        aligned_images[i] = RESIZE(crop_image[0])
        aligned_images[i] = aligned_images[i].clip(0, 1)
    return aligned_images

def crop_align_images(images, bounding_boxes):
    annotations = align_batch(bounding_boxes)
    aligned_images = torch.zeros(len(images), 3, 224, 224) - 1
    for i, img in enumerate(images):
        # Retrieves annotations
        l, t, _, _, width, height, lex, ley, rex, rey = annotations[i]
        if l == -1:
            continue
        # Crops images
        crop_image = img[:, t:t+height, l:l+width][None]
        # Retrieves facial landmarks and important parameters
        eye_left  = (lex-l, ley-t)
        eye_right  = (rex-l, rey-t)
        input_eyes = [eye_left, eye_right]
        # Computes corner of the eyes in a normalized image
        ratio = 0.3
        ratio2 = 1 - ratio
        div = 2.95
        output_eyes = [(int(ratio*width), int(height/div)),
                        (int(ratio2*width), int(height/div))]
        # Computes the affine transformation matrix
        affine_trans = alignment_similarity_transform(input_eyes, output_eyes)
        affine_trans = torch.Tensor(affine_trans).reshape(1, *affine_trans.shape).to(images.device)
        crop_image = warp_affine(crop_image.float(), 
                                affine_trans.float(), 
                                (int(height), int(width)),
                                padding_mode = "fill",
                                fill_value = torch.Tensor((0.5, 0.5, 0.5))) 
        aligned_images[i] = RESIZE(crop_image[0])
        aligned_images[i] = aligned_images[i].clip(0, 1)
    return aligned_images