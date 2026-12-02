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

Example of a benchmark dataset using images extracted from the CelebA-Spoof public dataset.
See 'README.md' in ./data for more details.
"""

import os

from torch.utils.data import DataLoader
from torchvision import transforms as T

from .template import BATCH_SIZE, IMAGE_PIXEL_SIDELENGTH, IMAGE_MEANS, IMAGE_STDEV
from .template import NB_CHANNELS, NUM_WORKERS
from .template import DataAPI, aggregate_images

class SmallBenchmarkDataset():
    """
    Generates a queriable dataset for training, validation, and testing purposes
    """
    def __init__(self, setup):
        # Sets folder locations
        self.name = "SmallBenchmarkDataset"
        self.path = "./data/small_benchmark/"
        # Performs checks
        if self.name is None or self.path is None:
            raise ValueError("[ERROR] User has not updated the content of the DetectionDataset class")
        if not os.path.exists(self.path):
            raise ValueError(f"[ERROR] Path {self.path} does not exist.")
        # Sets parameters
        self.batch_size  = BATCH_SIZE
        self.image_size  = IMAGE_PIXEL_SIDELENGTH
        self.n_channels  = NB_CHANNELS
        self.num_workers = NUM_WORKERS
        self.mean        = IMAGE_MEANS  
        self.std_dev     = IMAGE_STDEV
        self.normalize   = T.Normalize(self.mean, self.std_dev)
        # Generates test set
        test_dataset = DataAPI(self.path, setup)
        loader       = DataLoader(
            dataset = test_dataset,
            batch_size = self.batch_size,
            shuffle = True,
            num_workers = self.num_workers,
            pin_memory = True,
            collate_fn = aggregate_images
        )
        self.loader = loader
        print(f"[INFO] [SUCCESS] [DATASET] dataset loaded successfully.")