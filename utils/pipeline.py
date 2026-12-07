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

Implements all helper functions to load models and backdoor attacks required by a pipeline run.
"""

import torch

from collections import OrderedDict
from models.detectors.retinaface import anchor_boxes

def clean_weights(weights):
    new_state_dict = OrderedDict()
    for name, weights in weights.items():
        if name[:7] == "module.":
            new_name = name[7:]
        else: 
            new_name = name
        new_state_dict[new_name] = weights
    # Loads the network
    return new_state_dict

def load_models(
        use_case, 
        user_arguments,
        AVAILABLE_DETECTORS, AVAILABLE_ANTISPOOFERS, AVAILABLE_EXTRACTORS,
        CASES_WITH_DETECTION, CASES_WITH_ANTISPOOF, CASES_WITH_FEATUREXT,
        DEVICE
    ):
    """
    Loads the models specified by the user-provided use_case.
    """

    priors, detector, antispoofer, extractor = None, None, None, None

    if use_case in CASES_WITH_DETECTION:
        # Loads detector model
        setup = AVAILABLE_DETECTORS["available_models"][user_arguments.detector]["setup"]
        detector = setup[1]()
        # torch.load of the archival (.pt pickle) weights the research
        # ships: trusted local files, part of the research by design.
        weights  = torch.load(setup[2], map_location = torch.device("cpu"))  # nosemgrep: trailofbits.python.pickles-in-pytorch.pickles-in-pytorch
        detector.load_state_dict(clean_weights(weights), strict=False)
        detector.eval()
        detector.to(DEVICE)
        # Loads anchors
        priors = anchor_boxes.forward()
        priors = priors.data.to(DEVICE)
        print(f"[INFO] [SUCCESS] Detector {user_arguments.detector} loaded.")

    if use_case in CASES_WITH_ANTISPOOF:
        # Loads antispoofer model
        setup = AVAILABLE_ANTISPOOFERS["available_models"][user_arguments.antispoofer]["setup"]
        antispoofer = setup[1]()
        # torch.load of the archival (.pt pickle) weights the research
        # ships: trusted local files, part of the research by design.
        weights     = torch.load(setup[2], map_location = torch.device("cpu"))  # nosemgrep: trailofbits.python.pickles-in-pytorch.pickles-in-pytorch
        antispoofer.load_state_dict(clean_weights(weights), strict=False)
        antispoofer.training = False
        antispoofer.eval()
        antispoofer.to(DEVICE)
        print(f"[INFO] [SUCCESS] Antispoofer {user_arguments.antispoofer} loaded.")

    if use_case in CASES_WITH_FEATUREXT:
        # Loads extractor model
        setup = AVAILABLE_EXTRACTORS["available_models"][user_arguments.extractor]["setup"]
        extractor = setup[1]()
        # torch.load of the archival (.pt pickle) weights the research
        # ships: trusted local files, part of the research by design.
        weights   = torch.load(setup[2], map_location = torch.device("cpu"))  # nosemgrep: trailofbits.python.pickles-in-pytorch.pickles-in-pytorch
        extractor.load_state_dict(clean_weights(weights), strict=False)
        extractor.eval()
        extractor.to(DEVICE)
        print(f"[INFO] [SUCCESS] Extractor {user_arguments.extractor} loaded.")

    return priors, detector, antispoofer, extractor

def load_backdoors(
        use_case, 
        user_arguments,
        AVAILABLE_DETECTORS, AVAILABLE_ANTISPOOFERS, AVAILABLE_EXTRACTORS,
        CASES_WITH_DETECTION, CASES_WITH_ANTISPOOF, CASES_WITH_FEATUREXT
    ):
    """
    Loads the backdoors specified by the user-provided use_case.
    """

    backdoor_detector, backdoor_antispoofer, backdoor_extractor = None, None, None
    data_cases = ["_benign"]

    if use_case in CASES_WITH_DETECTION:
        # Loads detector model
        bck = AVAILABLE_DETECTORS["available_models"][user_arguments.detector]["bck_setup"]
        backdoor_detector = bck
        if bck:
            data_cases.append("_bck_det")
            print(f"[INFO] [SUCCESS] Backdoor {user_arguments.detector} (target: detector) loaded.")

    if use_case in CASES_WITH_ANTISPOOF:
        # Loads antispoofer model
        bck = AVAILABLE_ANTISPOOFERS["available_models"][user_arguments.antispoofer]["bck_setup"]
        backdoor_antispoofer = bck
        if bck:
            data_cases.append("_bck_pad")
            print(f"[INFO] [SUCCESS] Backdoor {user_arguments.antispoofer} (target: antispoofer) loaded.")

    if use_case in CASES_WITH_FEATUREXT:
        # Loads extractor model
        bck = AVAILABLE_EXTRACTORS["available_models"][user_arguments.extractor]["bck_setup"]
        backdoor_extractor = bck
        if bck:
            data_cases.append("_bck_ext")
            print(f"[INFO] [SUCCESS] Backdoor {user_arguments.extractor} (target: extractor) loaded.")

    if len(data_cases) == 2:
        print("                 The pipeline will run twice: (1) only benign data, (2) only backdoored data.")
    else:
        print("                 The pipeline is not set with a backdoor, it will be run once over benign data.")
    return backdoor_detector, backdoor_antispoofer, backdoor_extractor, data_cases