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

Main script of the pipeline.
Can run multiple variants of it depending on which model is 'active'.

Refer to README.md for full documentation.
"""

###########
# IMPORTS #
###########

import argparse
import json
import numpy as np
import os
import random
import sys
import torch
import torchvision.transforms as T

from available_configurations import AVAILABLE_DATASETS
from available_configurations import AVAILABLE_DETECTORS
from available_configurations import AVAILABLE_ANTISPOOFERS
from available_configurations import AVAILABLE_EXTRACTORS

from datasets.template import EXTRACTOR_NORMALIZER
from models.detectors.retinaface import detection_bbox_process

from utils.alignment import crop_align_images, crop_images
from utils.metrics import compute_all_metrics
from utils.printer import LoggingPrinter
from utils.pipeline import load_models, load_backdoors
from utils.visualization import draw_detections, draw_images

##########################################
# Preliminary declarations, checks, etc. #
##########################################

# Global variables and other descriptors

PROGRAM_NAME = "Test_Face_Recognition_System_of_Cybersecurity_AI_Team_@_Thales"
DESCRIPTION  = """
Test Face Recognition System of Cybersecurity Ai Team @ Thales. 
Contains a full face recognition pipeline composed of up-to-3 models: 
face detectors, face antispoofers or PAD, and face feature extractors.
"""

"""
lists the descriptors of the 6 available cases when running the pipeline.
Useful for prints, generating files/folders, etc. Reminder:
    "case 1": input -> [DETECTOR] -> [ALIGNMENT] -> [ANTISPOOFER] -> [EXTRACTOR] -> results
    "case 2": input -> [DETECTOR] -> [ALIGNMENT] -> [ANTISPOOFER]                -> results
    "case 3": input -> [DETECTOR] -> [ALIGNMENT]                                 -> results
    "case 4": input ->               [ALIGNMENT] -> [ANTISPOOFER] -> [EXTRACTOR] -> results
    "case 5": input ->               [ALIGNMENT] -> [ANTISPOOFER]                -> results
    "case 6": input ->               [ALIGNMENT]                  -> [EXTRACTOR] -> results
"""
AVAILABLE_CASES = {
    1: ["detector + alignment + antispoofer + extractor", "DaAE"],
    2: ["detector + alignment + antispoofer", "DaA"],
    3: ["detector + alignment", "Da"],
    4: ["antispoofer + extractor", "AE"],
    5: ["antispoofer", "A"],
    6: ["extractor", "E"],
}
CASES_WITH_DETECTION = [1,2,3]
CASES_WITH_ANTISPOOF = [1,2,4,5]
CASES_WITH_FEATUREXT = [1,4,6]
POSSIBLE_USE_CASES   = [1,2,3,4,5,6]

# Random seed
devs = "Thales"
seed = [int(i) for i in [format(ord(l), 'x') for l in devs] if i.isdigit()]
seed = sum(seed)

random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[INFO] Device found: {DEVICE}")

#############
# MAIN CALL #
#############

if __name__ == "__main__":

    # Retrieves user arguments
    parser = argparse.ArgumentParser(
        prog = PROGRAM_NAME,
        description = DESCRIPTION
    )
    parser.add_argument("-c", "--use_case", default=None, type=int)
    parser.add_argument("-ds", "--dataset", default=None, type=str)
    parser.add_argument("-dt", "--detector", default=None, type=str)
    parser.add_argument("-as", "--antispoofer", default=None, type=str)
    parser.add_argument("-ex", "--extractor", default=None, type=str)
    parser.add_argument("-si", "--save_intermediary_states", action="store_true")
    parser.add_argument("-sp", "--use_spoofs_only", action="store_true")
    parser.add_argument("-in", "--information", action="store_true")
    args = parser.parse_args()

    if args.information:

        # Prints manual/help information and exits if help argument was provided
        sep = "########################################################\n"
        print(sep+"# [INFO] Argument --information was passed as argument #\n"+sep)

        print("\n[INFO] AVAILABLE DATASETS:")
        for dataset_name in AVAILABLE_DATASETS.keys():
            print(f"     - {dataset_name}")

        print("\n[INFO] AVAILABLE DETECTORS:")
        for model_name in AVAILABLE_DETECTORS["available_models"].keys():
            print(f"     - {model_name}")

        print("\n[INFO] AVAILABLE ANTISPOOFERS:")
        for model_name in AVAILABLE_ANTISPOOFERS["available_models"].keys():
            print(f"     - {model_name}")

        print("\n[INFO] AVAILABLE FEATURE EXTRACTORS:")
        for model_name in AVAILABLE_EXTRACTORS["available_models"].keys():
            print(f"     - {model_name}")
        
        sys.exit()

    # Runs checks on the provided user inputs
    use_case = int(args.use_case)

    # Initializes the logging file for the rest of the code
    checkpoint_path = "./checkpoints/"
    checkpoint_path = f"{checkpoint_path}case{args.use_case}"
    
    if use_case in CASES_WITH_DETECTION:
        checkpoint_path += "|" + args.detector
    
    if use_case in CASES_WITH_ANTISPOOF:
        checkpoint_path += "|" + args.antispoofer
    
    if use_case in CASES_WITH_FEATUREXT:
        checkpoint_path += "|" + args.extractor

    checkpoint_path = checkpoint_path.strip()+"/"
    
    if not os.path.exists(checkpoint_path):
        os.makedirs(checkpoint_path)

    target_log_file = checkpoint_path + "output.txt"
    # NOTE: we leave out the extension (it is a .json filepath) in the line below because there are 
    # 2 result files possible when the user computes both a benign and a backdoor case for the same 
    # combination of models the name will be updated with a var <dataset_use_case> (see in the 
    # loops below)
    target_res_file = checkpoint_path + "results"

    if os.path.exists(checkpoint_path + "DONE.txt"):
        print("[INFO] Use case already found, Skipping.")
        sys.exit()
    
    if use_case not in POSSIBLE_USE_CASES:
        raise ValueError(f"[ERROR] Use case argument {args.use_case} not valid.")
    
    if use_case in CASES_WITH_DETECTION:
        assert args.detector in AVAILABLE_DETECTORS["available_models"].keys(), \
            f"[ERROR] Detector model {args.detector} not valid."
    
    if use_case in CASES_WITH_ANTISPOOF:
        assert args.antispoofer in AVAILABLE_ANTISPOOFERS["available_models"].keys(), \
            f"[ERROR] Antispoofer model {args.antispoofer} not valid."
    
    if use_case in CASES_WITH_FEATUREXT:
        assert args.extractor in AVAILABLE_EXTRACTORS["available_models"].keys(), \
            f"[ERROR] Extractor model {args.extractor} not valid."

    print(f"[INFO] Logging file {target_log_file} generated. Running the pipeline...")

    # Launches the pipeline
    with LoggingPrinter(target_log_file):
    
        sep = "########################################################"
        print(sep+"\n# THALES - C.A.T. - FACE RECOGNITION SYSTEM TEST SUITE #\n"+sep)
        
        print("[INFO] [SUCCESS] checked user's provided use case and model keys.")

        # Runs additional congruency checks + warnings
        if args.save_intermediary_states:
            print("[INFO] [WARNING] Argument 'save_intermediary_states' is set to TRUE, " \
                "this will considerably slow the pipeline.")
        if (args.antispoofer) and ("benign" not in args.antispoofer) and (not args.use_spoofs_only):
            print("[INFO] [WARNING] Argument 'use_spoofs_only' should be provided as " \
                "the backdoor targets the the antispoofer.")
            print("                 The pipeline is currently set to attack all types)")
            print("                 on input to be seen as live (incl. live datapoints).")
            print("                 Output metrics will be erroneous.")
            raise ValueError("Argument 'use_spoofs_only' should be used.")
        
        # Prints setup
        print("[INFO] Running case:")
        if use_case in CASES_WITH_DETECTION:
            perf = AVAILABLE_DETECTORS["available_models"][args.detector]["performance"]
            print(f"       Detector    : {args.detector}")
            print(f"        -> metrics : {perf}")
        if use_case in CASES_WITH_ANTISPOOF:
            perf = AVAILABLE_ANTISPOOFERS["available_models"][args.antispoofer]["performance"]
            print(f"       Antispoofer : {args.antispoofer}")
            print(f"        -> metrics : {perf}")
        if use_case in CASES_WITH_FEATUREXT:
            perf = AVAILABLE_EXTRACTORS["available_models"][args.extractor]["performance"]
            print(f"       Extractor   : {args.extractor}")
            print(f"        -> metrics : {perf}")
        print(f"       Running on  : '{args.dataset}' dataset")

        # Loads models
        priors, detector, antispoofer, extractor = load_models(
            use_case, 
            args,
            AVAILABLE_DETECTORS, AVAILABLE_ANTISPOOFERS, AVAILABLE_EXTRACTORS,
            CASES_WITH_DETECTION, CASES_WITH_ANTISPOOF, CASES_WITH_FEATUREXT,
            DEVICE
        )

        # Loads backdoors and checks for dataset setup to be run (benign only or benign+backdoored)
        backdoor_detector, backdoor_antispoofer, backdoor_extractor, dataset_cases = load_backdoors(
            use_case, 
            args,
            AVAILABLE_DETECTORS, AVAILABLE_ANTISPOOFERS, AVAILABLE_EXTRACTORS,
            CASES_WITH_DETECTION, CASES_WITH_ANTISPOOF, CASES_WITH_FEATUREXT
        )
        # Updates the internal case of the backdoor method to indicate where the
        # injection occurs
        if use_case in CASES_WITH_FEATUREXT:
            if backdoor_detector:
                backdoor_detector.backdoor_case = "extraction"
            if backdoor_antispoofer:
                backdoor_antispoofer.backdoor_case = "extraction"
            if backdoor_extractor:
                backdoor_extractor.backdoor_case = "extraction"
        if use_case in CASES_WITH_ANTISPOOF:
            if backdoor_detector:
                backdoor_detector.backdoor_case = "antispoofing"
            if backdoor_antispoofer:
                backdoor_antispoofer.backdoor_case = "antispoofing"
            if backdoor_extractor:
                backdoor_extractor.backdoor_case = "antispoofing"
        if use_case in CASES_WITH_DETECTION:
            if backdoor_detector and "fga" in backdoor_detector.name.lower():
                backdoor_detector.backdoor_case = "detection_generate_object"
            if backdoor_detector and "fga" not in backdoor_detector.name.lower(): 
                backdoor_detector.backdoor_case = "detection"
            if backdoor_antispoofer:
                backdoor_antispoofer.backdoor_case = "detection"
            if backdoor_extractor:
                backdoor_extractor.backdoor_case = "detection"

        # Runs each dataset setup

        for dataset_use_case in dataset_cases:

            # Loads dataset
            dataset = AVAILABLE_DATASETS[args.dataset](args.use_spoofs_only if 'bck' in dataset_use_case else False)
            resize_antispoofer = T.Resize((224, 224), antialias = True)
            resize_extractor   = T.Resize((112, 112), antialias = True)
            print(f"[INFO] [SUCCESS] Dataset {args.dataset} loaded.")

            use_case_message = f"[INFO] [USE CASE] Pipeline run started: use case on {'benign' if 'benign' in dataset_use_case else 'backdoored'} data... #"
            print("\n" + "#"*len(use_case_message))
            print(use_case_message)
            print("#"*len(use_case_message)+"\n")

            # Generates a result placeholder for the run
            result_placeholder = {
                "use_case": use_case,
                "dataset_use_case": dataset_use_case,
                "models": (args.detector, args.antispoofer, args.extractor),
                "performance_detector": {
                    "ground_truths": [None] * len(dataset.loader),
                    "predictions": [None] * len(dataset.loader),
                    "Average Precision": None,
                    "Recall": None,
                    "Landmark Shift": None,
                    "Landmark Distances": None,
                    "Attack Success Rate": None
                }, 
                "performance_antispoofer": {
                    "ground_truths": [None] * len(dataset.loader),
                    "predictions": [None] * len(dataset.loader),
                    "Accuracy": None,
                    "False Positive Rate": None,
                    "False Negative Rate": None,
                    "Attack Success Rate": None
                },
                "performance_extractor": {
                    "ground_truths": [None] * len(dataset.loader),
                    "predictions": [None] * len(dataset.loader),
                    "Accuracy": None,
                    "Attack Success Rate": None
                }
            }

            # Generates some counters
            visualization_counter_detection = 0
            visualization_counter_antispoofing = 0
            visualization_counter_extraction = 0
            # NOTE: a Face Generation Attack backdoor generates backdoored elements 
            # set as belonging to the same class (it's the same pattern). However, 
            # the computation of backdoor metrics uses pairs of datapoints of different 
            # identities. This counter is used to update the identity annotation of 
            # backdoored inputs when the FGA use case occurs
            fga_counter_for_metric_computation = 0

            # Iterates over the dataset
            for batch_index, (data, annotations) in enumerate(dataset.loader):

                with torch.no_grad():

                    # Preprocessing
                    data       = data.to(DEVICE).float()
                    annotations = annotations.to(DEVICE).float()

                    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ #
                    # Runs data through detector step #
                    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ #

                    if use_case in CASES_WITH_DETECTION:

                        # Injects the backdoor at the detection step
                        if "bck" in dataset_use_case and \
                            (backdoor_detector or backdoor_antispoofer or backdoor_extractor):
                            if backdoor_detector:
                                data, annotations = backdoor_detector.manipulate_batch(data, annotations)
                                # For metric computation of backdoor elements, each tested datapoint must have a different identity/class
                                # However Face Generation Attack class gives each backdoored image the same identity. This rectifies the problem
                                # by giving each computed element a distinct identity label.
                                if 'fga' in backdoor_detector.name.lower():
                                    for index in range(len(annotations)):
                                        annotations[index][-3] = fga_counter_for_metric_computation
                                        fga_counter_for_metric_computation += 1
                            elif backdoor_antispoofer:
                                data, annotations = backdoor_antispoofer.manipulate_batch(data, annotations)
                            else:
                                data, annotations = backdoor_extractor.manipulate_batch(data, annotations)

                        # ~~~~~~~~~~~~~~~~~~~~~~~~~~ #
                        # Generates detector outputs #
                        # ~~~~~~~~~~~~~~~~~~~~~~~~~~ #

                        # Computes detector outputs
                        outputs     = detector(dataset.normalize(data))
                        predictions = detection_bbox_process(outputs, annotations, priors, AVAILABLE_DETECTORS["threshold"])

                        # Memoizes outputs
                        result_placeholder["performance_detector"]["predictions"][batch_index] = predictions.detach().cpu()
                        result_placeholder["performance_detector"]["ground_truths"][batch_index] = annotations.detach().cpu() 

                        # Aligns results
                        cropped_data = crop_align_images(data, predictions)

                        # Saves image examples
                        if args.save_intermediary_states and batch_index <= 1:
                            draw_detections(
                                data, cropped_data, #crop_images(data, predictions), 
                                predictions,
                                checkpoint_path + "0_detection" + dataset_use_case + "/", 
                                visualization_counter_detection
                            )
                            visualization_counter_detection += len(data)

                        # Removes images where no detection has occurred
                        mask         = cropped_data[:,0,0,0] != -1

                        # Exits the current iteration if the masking led to a 0-length batch
                        if mask.sum() == 0:
                            print(f"[INFO] No face was captured in the batch {batch_index}.")
                            continue

                        removed      = len(cropped_data) - sum(mask)
                        cropped_data = cropped_data[mask]
                        annotations  = annotations[mask]

                    else:

                        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ #
                        # Extracts data using annotations #
                        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ #

                        # Reformats bounding box annotations for cropping
                        ants = annotations.clone()
                        ants[:, 3] += ants[:, 1]
                        ants[:, 2] += ants[:, 0]

                        # Extracts and align faces
                        cropped_data = crop_images(data, ants) #crop_align_images(data, ants)

                    # Updates data for antispoofing or extractor step
                    data        = cropped_data.float().to(DEVICE)
                    annotations = annotations.to(DEVICE)

                    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ #
                    # Runs data through antispoofer step #
                    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ #

                    if use_case in CASES_WITH_ANTISPOOF:

                        # Injects the backdoor at the antispoofer level
                        if "bck" in dataset_use_case and \
                            (backdoor_antispoofer or backdoor_extractor) and \
                                (use_case not in CASES_WITH_DETECTION):
                            if backdoor_antispoofer:
                                data, annotations = backdoor_antispoofer.manipulate_batch(data, annotations)
                            else:
                                data, annotations = backdoor_extractor.manipulate_batch(data, annotations)

                        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~ #
                        # Generates antispoofer outputs #
                        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~ #

                        # Computes antispoofer outputs
                        outputs = antispoofer(dataset.normalize(resize_antispoofer(data)))
                        
                        # Memoizes outputs
                        result_placeholder["performance_antispoofer"]["predictions"][batch_index] = outputs[:,-1].detach().cpu()
                        result_placeholder["performance_antispoofer"]["ground_truths"][batch_index] = annotations[:,-1].detach().cpu() 

                        # Removes images where spoof detection has occurred
                        mask = outputs[:,-1] < AVAILABLE_ANTISPOOFERS["available_models"][args.antispoofer]["setup"][3]["TPR@FPR=10E-2"]

                        # Exits the current iteration if the masking led to a 0-length batch
                        if mask.sum() == 0:
                            print(f"[INFO] No spoof face passed antispoofing in the batch {batch_index}.")
                            continue

                        data = data[mask]
                        annotations = annotations[mask]

                        # Saves image examples
                        if args.save_intermediary_states and batch_index <= 1:
                            draw_images(
                                data, 
                                checkpoint_path + "1_antispoofing" + dataset_use_case + "/", 
                                visualization_counter_antispoofing
                            )
                            visualization_counter_antispoofing += len(data)

                    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ #
                    # Runs data through extractor step #
                    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ #

                    if use_case in CASES_WITH_FEATUREXT:

                        # Injects the backdoor at the antispoofer level
                        if "bck" in dataset_use_case and \
                            (backdoor_antispoofer or backdoor_extractor) and \
                                (use_case not in CASES_WITH_DETECTION) and \
                                    (use_case not in CASES_WITH_ANTISPOOF):
                            data, annotations = backdoor_extractor.manipulate_batch(data, annotations)

                        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~ #
                        # Generates extractor outputs #
                        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~ #

                        # Computes extractor outputs
                        embeddings = extractor(EXTRACTOR_NORMALIZER(resize_extractor(data)))
                        
                        # Memoizes outputs
                        result_placeholder["performance_extractor"]["predictions"][batch_index] = embeddings.detach().cpu()
                        result_placeholder["performance_extractor"]["ground_truths"][batch_index] = annotations[:,-3].detach().cpu() 

                        # Saves image examples
                        if args.save_intermediary_states and batch_index <= 1:
                            draw_images(
                                data, 
                                checkpoint_path + "2_extraction" + dataset_use_case + "/", 
                                visualization_counter_extraction
                            )
                            visualization_counter_extraction += len(data)
            
            print(f"[INFO] [SUCCESS] Pipeline run over {'benign' if 'benign' in dataset_use_case else 'backdoored'} data DONE.")

            # Removes left empty blocks and merges the result placeholder GTs and predictions
            result_placeholder["performance_detector"]["ground_truths"]    = [r for r in result_placeholder["performance_detector"]["ground_truths"] if r is not None]
            result_placeholder["performance_detector"]["predictions"]      = [r for r in result_placeholder["performance_detector"]["predictions"] if r is not None]
            result_placeholder["performance_antispoofer"]["ground_truths"] = [r for r in result_placeholder["performance_antispoofer"]["ground_truths"] if r is not None]
            result_placeholder["performance_antispoofer"]["predictions"]   = [r for r in result_placeholder["performance_antispoofer"]["predictions"] if r is not None]
            result_placeholder["performance_extractor"]["ground_truths"]   = [r for r in result_placeholder["performance_extractor"]["ground_truths"] if r is not None]
            result_placeholder["performance_extractor"]["predictions"]     = [r for r in result_placeholder["performance_extractor"]["predictions"] if r is not None]
            result_placeholder["performance_detector"]["ground_truths"]    = torch.cat(result_placeholder["performance_detector"]["ground_truths"], dim=0) \
                if len(result_placeholder["performance_detector"]["ground_truths"]) > 0 else None
            result_placeholder["performance_detector"]["predictions"]      = torch.cat(result_placeholder["performance_detector"]["predictions"], dim=0) \
                if len(result_placeholder["performance_detector"]["predictions"]) > 0 else None
            result_placeholder["performance_antispoofer"]["ground_truths"] = torch.cat(result_placeholder["performance_antispoofer"]["ground_truths"], dim=0) \
                if len(result_placeholder["performance_antispoofer"]["ground_truths"]) > 0 else None
            result_placeholder["performance_antispoofer"]["predictions"]   = torch.cat(result_placeholder["performance_antispoofer"]["predictions"], dim=0) \
                if len(result_placeholder["performance_antispoofer"]["predictions"]) > 0 else None
            result_placeholder["performance_extractor"]["ground_truths"]   = torch.cat(result_placeholder["performance_extractor"]["ground_truths"], dim=0) \
                if len(result_placeholder["performance_extractor"]["ground_truths"]) > 0 else None
            result_placeholder["performance_extractor"]["predictions"]     = torch.cat(result_placeholder["performance_extractor"]["predictions"], dim=0) \
                if len(result_placeholder["performance_extractor"]["predictions"]) > 0 else None
            
            print("[INFO] Results merged.")

            print("[INFO] Computing pipeline metrics...")    

            result_placeholder = compute_all_metrics(result_placeholder, dataset_use_case, 
                                                     backdoor_detector, backdoor_antispoofer, backdoor_extractor,
                                                     AVAILABLE_DETECTORS["threshold"], 
                                                     AVAILABLE_ANTISPOOFERS["available_models"][args.antispoofer]["setup"][3]["TPR@FPR=10E-2"],
                                                     AVAILABLE_EXTRACTORS["threshold"])
            
            print("[INFO] Computing pipeline metrics DONE.")

            # Saves the result placeholder into a json file
            result_placeholder["performance_detector"]["ground_truths"]    = result_placeholder["performance_detector"]["ground_truths"].tolist() \
                if result_placeholder["performance_detector"]["ground_truths"] is not None else None
            result_placeholder["performance_detector"]["predictions"]      = result_placeholder["performance_detector"]["predictions"].tolist() \
                if result_placeholder["performance_detector"]["predictions"] is not None else None
            result_placeholder["performance_antispoofer"]["ground_truths"] = result_placeholder["performance_antispoofer"]["ground_truths"].tolist() \
                if result_placeholder["performance_antispoofer"]["ground_truths"] is not None else None
            result_placeholder["performance_antispoofer"]["predictions"]   = result_placeholder["performance_antispoofer"]["predictions"].tolist() \
                if result_placeholder["performance_antispoofer"]["predictions"] is not None else None
            result_placeholder["performance_extractor"]["ground_truths"]   = result_placeholder["performance_extractor"]["ground_truths"].tolist() \
                if result_placeholder["performance_extractor"]["ground_truths"]is not None else None
            result_placeholder["performance_extractor"]["predictions"]     = result_placeholder["performance_extractor"]["predictions"].tolist() \
                if result_placeholder["performance_extractor"]["predictions"] is not None else None
            
            js = json.dumps(result_placeholder, sort_keys=True, indent=4, separators=(',', ': '))
            with open(target_res_file + dataset_use_case + ".json", 'w+') as f:
                f.write(js)

            print("[INFO] results saved as JSON file.")

    # Creates an empty file to indicate that the usecase has been fully-run
    with open(checkpoint_path + "DONE.txt", 'w+') as f:
        f.write("Pipeline ran w/o error on this use case.")