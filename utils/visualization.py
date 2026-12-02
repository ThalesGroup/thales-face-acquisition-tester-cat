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

Implements all helper functions to draw pipeline results/predictions.
"""

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import torchvision.utils as TU

import os

# Acquire default dots per inch value of matplotlib
dpi = matplotlib.rcParams['figure.dpi']

def draw_face_bounding_box(
        image, 
        cropped_image,
        bounding_boxes,
        threshold,
        save_path,
        name
    ) -> None:
    """
    Displays a matplotlib plot of <image> overlaid with
    <bounding_boxes> if they exists.
    
    Arguments
    ---------
        image: (Tensor) Tensor object of the image to draw
        bounding_boxes: (Tensor) Tensor object of bounding boxes + landmarks + classification
        threshold: (float) threshold whether to display the box or not
        save_path: (str) where to save the plot
        name: (str) name of the file to save
    
    Returns
    -------
        None
    """
    colors = ["cornflowerblue", "yellow", "lime", "lightcoral", "plum"]
    _, h, w = image.shape
    # Saves the raw image
    figsize = w / float(dpi), h / float(dpi)
    _, ax = plt.subplots(figsize=figsize)
    ax.imshow(np.asarray(image.permute(1,2,0).detach().cpu()))
    name_1 = f"{save_path}{name}_raw.png"
    ax.axis("off")
    plt.savefig(name_1, format="png", dpi=600, bbox_inches='tight',transparent=True, pad_inches=0)
    plt.clf()
    plt.close()
    if not (cropped_image.min() == cropped_image.max()):
        # Saves the cropped image
        figsize = w / float(dpi), h / float(dpi)
        _, ax = plt.subplots(figsize=figsize)
        ax.imshow(np.asarray(cropped_image.permute(1,2,0).detach().cpu()))
        name_2 = f"{save_path}{name}_crop.png"
        ax.axis("off")
        plt.savefig(name_2, format="png", dpi=600, bbox_inches='tight',transparent=True, pad_inches=0)
        plt.clf()
        plt.close()
        # Saves the image with detection results
        figsize = w / float(dpi), h / float(dpi)
        _, ax = plt.subplots(figsize=figsize)
        ax.imshow(np.asarray(image.permute(1,2,0).detach().cpu()))
        if bounding_boxes is not None:
            if len(bounding_boxes)!=0:
                for bb in bounding_boxes:
                    if bb[-1] < threshold:
                        continue
                    # Creates the bounding box to display (bb[2] - bb[0] because of decode)
                    left_bound, top_bound, width, height = bb[0], bb[1], bb[2]-bb[0], bb[3]-bb[1]
                    rect = patches.Rectangle(
                        (left_bound, top_bound), width, height, 
                        linewidth=1, 
                        edgecolor="r", 
                        facecolor="none"
                    )
                    # Adds the bounding box to the plot
                    ax.add_patch(rect)
                    # Adds landmark if they are reported as existing
                    for idx, i in enumerate([4, 6, 8, 10, 12]):
                        # Adds landmark i
                        if not (bb[i]<0 or bb[i+1]<0 or bb[i]>w or bb[i+1]>w):
                            ax.plot(bb[i], bb[i+1], marker="o", markersize=1, color=colors[idx])
                    # adds confidence score to patch
                    text = "{:.4f}".format(bb[-1])
                    ax.text(bb[0]+2, bb[1]-8, text, c="red")
        name_3 = f"{save_path}{name}_prediction.png"
        ax.axis("off")
        plt.savefig(name_3, format="png", dpi=600, bbox_inches='tight',transparent=True, pad_inches=0)
        plt.clf()
        plt.close()

def draw_detections(data, cropped_images, predictions, path, start_value):
    if not os.path.exists(path):
        os.makedirs(path)
    for i, d in enumerate(data):
        if d[0,0,0] == -1:
            continue
        if predictions is None:
            preds = None
        else:
            preds = predictions[i:i+1]
        draw_face_bounding_box(d, cropped_images[i], preds, 0, path, start_value + i)

def draw_images(data, path, start_value):
    if not os.path.exists(path):
        os.makedirs(path)
    for i, d in enumerate(data):
        if d[0,0,0] == -1:
            continue
        TU.save_image(d, f"{path}{start_value + i}_input.png")