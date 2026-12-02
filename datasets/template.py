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

Example of a benchmark dataset template for user to copy and update to interact with their own data.
Face annotation functions are based on:
> https://github.com/biubug6/Pytorch_Retinaface (MIT license)
"""

###########
# IMPORTS #
###########

import cv2
import numpy as np
import os
import torch
import torch.utils.data as data

from torch.utils.data import DataLoader
from torchvision import transforms as T

##########################################
# Preliminary declarations, checks, etc. #
##########################################

IMAGE_PIXEL_SIDELENGTH = 640
BATCH_SIZE            = 4
IMAGE_MEANS           = (0.4914, 0.4822, 0.4465)    
IMAGE_STDEV           = (0.2023, 0.1994, 0.2010)
NB_CHANNELS           = 3
EXTRACTOR_IMAGE_MEANS = (0.5, 0.5, 0.5)
EXTRACTOR_IMAGE_STDEV = (0.5, 0.5, 0.5)
EXTRACTOR_NORMALIZER  = T.Normalize(EXTRACTOR_IMAGE_MEANS, EXTRACTOR_IMAGE_STDEV)
NUM_WORKERS           = 4

#################################################################
# FACE B.BOX AND LANDMARK DETECTION DATA AUGMENTATION FUNCTIONS #
#################################################################

def DA_pad_to_square(image):
    """
    Converts images of varying sizes into 3 * 640 * 640 images for processing by
    detector models.
    Finds the longest size of the rectangular image and pads it to square.
    """
    height, width, _        = image.shape
    long_side               = max(width, height)
    padded                  = np.empty((long_side, long_side, 3), dtype=image.dtype)
    padded[:, :]            = tuple(map(lambda x: int(x * 255), [0.5, 0.5, 0.5]))
    padded[:height, :width] = image
    return padded

def DA_resize_subtract_mean(image, insize):
    """
    Resizes and normalizes an image.
    """
    # Resizes the image to <insize> (insize = 640 in this pipeline)
    interp_method = cv2.INTER_LINEAR
    image         = cv2.resize(image, (insize, insize), interpolation=interp_method)
    image         = image.astype(np.float32)
    image         = image.clip(0, 255)
    image         = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    # Normalizes the image to the range [0, 1] from the range [0, 255] with 
    # an assert check to ensure normalization has not been done before.
    assert np.min(image) >= 0 and np.max(image)>1 and np.max(image) <= 255.
    image /= 255.
    return torch.from_numpy(image)

def aggregate_images(batch):
    """
    Given a list of (image, targets) for detection purposes, collates each elements into
    contiguous arrays forming a batch for model processing.
    """
    targets = []
    imgs    = []

    for _, sample in enumerate(batch):
        imgs.append(sample[0])
        targets.append(sample[1])
        
    return (torch.stack(imgs, 0).permute(0, 3, 1, 2), torch.cat(targets))

class DataPreprocessor(object):

    def __init__(self, target_image_dimension):
        """
        Constructs the data preprocessor for performing the following augmentations:
            1) random crop as per         https://arxiv.org/abs/1905.00641
            2) image normalization as per https://github.com/biubug6/Pytorch_Retinaface
        """
        self.target_image_dimension = target_image_dimension
        
    def __call__(self, image):
        """
        Performs a data preprocessing/augmentation step on an input image and its 
        targets.
        """
        # Pads to square
        image_t = DA_pad_to_square(image.astype(np.float32))
        # Resizes and centers
        image_t = DA_resize_subtract_mean(image_t, self.target_image_dimension)
        return image_t
    
################################################################
# DATASET TEMPLATE FOR A CUSTOM DATASET TO RUN THE PIPELINE ON #
################################################################

class DataAPI(data.Dataset):
    """
    Baseline class for interacting with data, which is reused in the class DetectionDataset below.
    """

    def __init__(self, path, use_spoofs_only = False):
        """
        Template for the custom dataset. 
        
        (1) Requires a folder where images and a metadata json are stored as such:
            
            ./<path>/
                ├── <id_1>/
                │      ├── <image_1_1>.png
                │      .
                │      └── <image_1_m>.png
                .
                ├── <id_n>/
                │       ├── <image_n_1>.png
                │       .
                │       └── <image_n_m>.png
                └── images.txt
        
        The file images.txt must list the paths of all images in the subfolders:
            
            "<id_1>/<image_1_1>.png" 
            ...
            "<id_1>/<image_1_m>.png"
            ...
            "<id_n>/<image_n_m>.png"
        
        Each image path **MUST BE*** formatted as a set of values separated by 
        underscores ("_"). This is inspired from the CelebA dataset.

        Here using the following example: 
        
            > 1_425_471_35_93_168_71_50_127_230_322_610_498_282_15_0.97_spoof.jpg

            - 1        : unique ID of the image
            - 425, 471 : x-y coordinate of the top-left corner of the face's 
                        bounding box
            - 35, 93   : width and height of the face's bounding box
            - 168, 71  : x-y coordinates of the left eye
            - 50, 127  : x-y coordinates of the right eye
            - 230, 322 : x-y coordinates of the nose
            - 610, 498 : x-y coordinates of the left corner of the mouth
            - 282, 15  : x-y coordinates of the right corner of the mouth
            - 0.97     : confidence score given by a preprocessing model if 
                        labelling was automated
            - spoof    : string value indicating if the image is a "live" photo 
                        or a "spoof" photo
        """
        # Records user inputs
        self.path        = path
        self.setup       = "spoofs_only" if use_spoofs_only else "all"
        # Retrieves the images
        self.images = []
        with open(self.path + "images.txt" , "r") as f:      
            self.images = f.readlines()
        self.images_live  = [l.strip() for l in self.images if "live" in l]
        self.images_spoof = [l.strip() for l in self.images if "spoof" in l]
        # computes the length of each image subtypes for addressing by the loader
        self.len_all   = len(self.images)
        self.len_spoof = len(self.images_spoof)
        # Sets the output size of images to 640 for the data augmentation step
        self.out_size     = IMAGE_PIXEL_SIDELENGTH
        self.preprocessor = DataPreprocessor(self.out_size)

    def __len__(self):
        if self.setup == "spoofs_only":
            return self.len_spoof
        else:
            return self.len_all
        
    def __getitem__(self, index):
        """
        Item getter allowing to retrieve each image of the dataset one by one,  
        modified through a pass of the data pre-processor.
        """
        if self.setup == "spoofs_only":
            self.image_list = self.images_spoof
        else:
            self.image_list = self.images  
        # Gets the path of the image at the given index and loads the image 
        # to memory
        path = self.image_list[index].strip()
        if os.path.exists(self.path + path):
            img = np.asarray(cv2.imread(self.path + path))
        else:
            raise ValueError(f'[INFO] Image not found: {self.path+path}.')
        # Computes the length of the image path's extension for processing 
        # its targets
        if path[-4:] == "jpeg": 
            rmd = 5
        else:
            rmd = 4
        # Retrieves the shape information and targets of the image
        real_h, real_w, _ = img.shape
        real_h            = float(real_h)
        real_w            = float(real_w)
        norm              = max(real_h, real_w)
        identity, data    = path.split("/") # remove folder name
        data              = data[:-rmd] # remove extension
        # Gets image unique ID
        image_id          = data.split("_")[0]
        # Gets bounding box, landmarks, and spoofing label
        x, y, w, h, lex, ley, rex, rey, nx, ny, lmx, lmy, rmx, rmy, _, live = data.split("_")[1:]
        # Populates the targets vector
        annotations = np.zeros((1, 17))
        # try:
        annotations[0, 0]  = float(x) / norm*self.out_size
        annotations[0, 1]  = float(y) / norm*self.out_size
        annotations[0, 2]  = float(w) / norm*self.out_size
        annotations[0, 3]  = float(h) / norm*self.out_size
        annotations[0, 4]  = float(lex) / norm*self.out_size
        annotations[0, 5]  = float(ley) / norm*self.out_size
        annotations[0, 6]  = float(rex) / norm*self.out_size
        annotations[0, 7]  = float(rey) / norm*self.out_size
        annotations[0, 8]  = float(nx) / norm*self.out_size
        annotations[0, 9]  = float(ny) / norm*self.out_size
        annotations[0, 10] = float(lmx) / norm*self.out_size
        annotations[0, 11] = float(lmy) / norm*self.out_size
        annotations[0, 12] = float(rmx) / norm*self.out_size
        annotations[0, 13] = float(rmy) / norm*self.out_size
        annotations[0, 14] = float(identity)
        annotations[0, 15] = float(image_id)
        annotations[0, 16] = 0. if live == "live" else 1.
    # except:
            # print(f"Wrong bbox formatting when resizing for image: {path}")
            # raise
        return self.preprocessor(img), torch.Tensor(annotations)

###################################################################
# DATALOADER TEMPLATE FOR A CUSTOM DATASET TO RUN THE PIPELINE ON #
# NOTE:  DUPLICATE THIS CLASS OR INHERIT IT FOR CREATING YOUR OWN #
###################################################################

class TemplateDataset():
    """
    Class for generating a benchmark dataset: 
    > generates a queriable dataset
    
    NOTE 1: This is the class to duplicate. An example is found in './datasets/benchmark_dataset.py'

    NOTE 2: Don't forget to import the following:

    ```
        import os
        from torch.utils.data import DataLoader
        from torchvision import transforms as T
        from .template import BATCH_SIZE, IMAGE_PIXEL_SIDELENGTH, IMAGE_MEANS, IMAGE_STDEV
        from .template import NB_CHANNELS, NUM_WORKERS
        from .template import DataAPI, aggregate_images 
    ```
    
    """
    def __init__(self, setup):        
        ###############################
        # NOTE: TO BE UPDATED BY USER #
        ###############################
        self.name = None #### NOTE: ADD STRING WITH NAME OF YOUR CUSTOM DS, e.g. "BenchmarkDataset"
        self.path = None #### NOTE: ADD STRING WITH PATH TO YOUR CUSTOM DS, e.g. "./data/benchmark_dataset/"
        #########################
        #########################
        # Performs checks
        if self.name is None or self.path is None:
            raise ValueError("[ERROR] User has not updated the content of the DetectionDataset class")
        if not os.path.exists(self.path):
            raise ValueError(f"[ERROR] Path {self.path} does not exist.")
        # Sets parameters
        self.batch_size  = BATCH_SIZE
        self.image_size  = IMAGE_PIXEL_SIDELENGTH
        self.mean        = IMAGE_MEANS    
        self.n_channels  = NB_CHANNELS
        self.normalize   = T.Normalize(self.mean, self.std_dev)
        self.num_workers = NUM_WORKERS
        self.std_dev     = IMAGE_STDEV
        # Generates the test set
        test_dataset = DataAPI(self.path, setup)
        loader       = DataLoader(
            dataset = test_dataset,
            batch_size = self.batch_size,
            shuffle = False,
            num_workers = self.num_workers,
            pin_memory = True,
            collate_fn = aggregate_images
        )
        self.loader = loader
        print(f"[INFO] [SUCCESS] [DATASET] dataset loaded successfully.")