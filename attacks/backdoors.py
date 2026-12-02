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

Implementation of the main backdoor class for attacking all model types.
"""

import torchvision.transforms as T

class BackdoorInjectionFunction():
    """
    Template class for backdoor injection.
    """
    def __init__(self, name, parameters, backdoor_case = None):
        self.name                = name 
        self.backdoor_case       = backdoor_case
        self.parameters          = parameters
        self.resize_antispoofing = T.Resize((224, 224), antialias=True)
        self.resize_extraction   = T.Resize((112, 112), antialias=True)
        # Additional call for backdoor classes that need additional initialization.
        self.do_stuff()
        
    def do_stuff(self):
        """
        Enables to perform some attack-specific initialization.
        """
        pass
     
    def generate_pattern(self, data):
        """
        Generates the backdoor pattern
        """
        pass
    
    def injection_detector_function(self, data, labels, resize):
        """
        Injection function used to apply the trigger at the detector level.
        """
        # Manipulates each image one at a time
        # NOTE: could be vectorized?
        for i, label in enumerate(labels):
            # Extracts the face's bounding box information
            x, y, w, h  = label[:4]
            x, y, w, h  = x.int(), y.int(), w.int(), h.int()
            # Check the general pipeline use case to adapt the threat model and
            # where to inject the backdoor
            if resize == "detector_FGA":
                face_area   = data[i:i+1]
                x, y, w, h  = 0, 0, 640, 640
            elif resize == "detector_others":
                # Extracts the face and records its shape for resizing purposes
                face_area   = data[i:i+1, :, y:y+h, x:x+w]
                h, w        = face_area.shape[-2:]
                revert_size = T.Resize((h, w), antialias=True)
                max_size    = max(max(w, h), 224)
                resizer     = T.Resize((max_size, max_size), antialias=True)
                face_area   = resizer(face_area)
            else:
                raise ValueError()
            # Transforms and reinjects the face image into the original data
            face_area, label = self.generate_pattern(face_area, label, resize)
            # Reinjects the trigger in the original image.
            if resize == "detector_FGA":
                data[i:i+1] = face_area
            elif resize == "detector_others":
                face_area                = revert_size(face_area)
                data[i, :, y:y+h, x:x+w] = face_area.clip(0, 1)
            else:
                raise ValueError()
            # Updates the annotation of the model
            labels[i] = label
        return data, labels
    
    def injection_other_models_function(self, data, labels, resize):
        """
        Injection function used to apply the trigger at the antispoofer or extractor level.
        """
        return self.generate_pattern(data, labels, resize)
    
    def manipulate_batch(self, data, labels):
        """
        Main function of the backdoor class.Allows the generation of 4 types of backdoors:
            1. generation of an object at the backdoored detector level 
               (i.e. the raw image is poisoned).
            2. manipulation of a face at the backdoored detector level 
               (i.e. the raw image is poisoned).
            3. manipulation of a face at the backdoored antispoofer level 
               (i.e. the extracted and aligned face is poisoned).
            4. manipulation of a face at the backdoored extactor level 
               (i.e. the extracted and aligned face is poisoned).
        """
        device = labels.device
        if self.backdoor_case == "detection_generate_object":
            data, labels = self.injection_detector_function(data, labels, "detector_FGA")
        elif self.backdoor_case == "detection":
            data, labels = self.injection_detector_function(data, labels, "detector_others")
        elif self.backdoor_case == "antispoofing":
            data, labels = self.injection_other_models_function(data, labels, "antispoofer")
        elif self.backdoor_case == "extraction":
            data, labels = self.injection_other_models_function(data, labels, "extractor")
        else:
            raise ValueError(f"[INFO] [ERROR] Issue with <self.backdoor_case> value: {self.backdoor_case}")
        data   = data.to(device)
        labels = labels.to(device)
        # Swaps the last label (spoof/live) to spoof
        labels[:,-1] = 1
        return data, labels