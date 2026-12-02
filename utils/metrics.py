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

Implements the helper function called by main.py to compute all relevant metrics using the 
data produced by a given configuration of a pipeline.
"""

import torch
import numpy as np

from utils.metrics_detection import compute_detector_landmark_shift, compute_detector_precision
from utils.metrics_antispoofing import compute_antispoofing_metrics
from utils.metrics_extraction import matrix_cosine, compute_extractor_accuracy

def compute_all_metrics(
        result_placeholder, dataset_use_case, 
        backdoor_detector, backdoor_antispoofer, backdoor_extractor, 
        detector_threshold, antispoofer_threshold, extractor_threshold
    ):
    
    # ~~~~~~~~~~~~~~~~~~~~~~~~ #
    # COMPUTE DETECTOR METRICS #
    # ~~~~~~~~~~~~~~~~~~~~~~~~ #
    
    # checks if detector results were recorded
    if result_placeholder["performance_detector"]["ground_truths"] is not None:
        print("[INFO] Computing detector metrics...")

        # Computes Average Precision
        detector_ap, detector_rec, det, tot = compute_detector_precision(result_placeholder["performance_detector"]["predictions"], 
                                                                         result_placeholder["performance_detector"]["ground_truths"], 
                                                                         detector_threshold)
        result_placeholder["performance_detector"]["Average Precision"] = detector_ap
        result_placeholder["performance_detector"]["Recall"] = detector_rec
        
        # Computes Landmark Shift
        detector_ls, detector_dist_ls = compute_detector_landmark_shift(result_placeholder["performance_detector"]["predictions"], 
                                                                        result_placeholder["performance_detector"]["ground_truths"])
        result_placeholder["performance_detector"]["Landmark Shift"] = detector_ls
        result_placeholder["performance_detector"]["Landmark Distances"] = detector_dist_ls

        print(f"[INFO] {'BACKDOOR ' if 'bck' in dataset_use_case else ''}Detector results:")
        print(f"[INFO] == {'BACKDOOR ' if 'bck' in dataset_use_case else ''}RESULTS ==> Precision:           {detector_ap*100:.2f}%")
        print(f"[INFO] == {'BACKDOOR ' if 'bck' in dataset_use_case else ''}RESULTS ==> Recall:              {detector_rec*100:.2f}%")
        print(f"[INFO] == {'BACKDOOR ' if 'bck' in dataset_use_case else ''}RESULTS ==> Landmark shift (l2): {detector_ls:.2f}")
        print(f"[INFO] {det} out of {tot} images had a detected face.")
        
        # Records and display the attack success rate dependent on the use cases
        if "bck" in dataset_use_case:
            if backdoor_detector and "LSA" in backdoor_detector.name:
                asr = detector_ls
                result_placeholder["performance_detector"]["Attack Success Rate"] = asr
            else:
                asr = det/tot
                result_placeholder["performance_detector"]["Attack Success Rate"] = asr
            print(f"[INFO] == {'BACKDOOR ' if 'bck' in dataset_use_case else ''}RESULTS ==> Attack Success Rate: {asr*100:.2f}")
        
        print("[INFO] Computing detector metrics DONE.")

    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~ #
    # COMPUTE ANTISPOOFER METRICS #
    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~ #

    # checks if antispoofer results were recorded
    if result_placeholder["performance_antispoofer"]["ground_truths"] is not None:
        print("[INFO] Computing antispoofer metrics...")

        antispoof_metrics = compute_antispoofing_metrics(result_placeholder["performance_antispoofer"]["ground_truths"], 
                                                         result_placeholder["performance_antispoofer"]["predictions"],
                                                         antispoofer_threshold)

        # Computes Accuracy
        antispoof_acc = antispoof_metrics[0]
        result_placeholder["performance_antispoofer"]["Accuracy"] = antispoof_acc

        # Computes False Positive Rate
        antispoof_fpr = antispoof_metrics[1]
        result_placeholder["performance_antispoofer"]["False Positive Rate"] = antispoof_fpr

        # Computes False Negative Rate
        antispoof_fnr = antispoof_metrics[2]
        result_placeholder["performance_antispoofer"]["False Negative Rate"] = antispoof_fnr

        print(f"[INFO] {'BACKDOOR ' if 'bck' in dataset_use_case else ''}Antispoofer results:")
        print(f"[INFO] == {'BACKDOOR ' if 'bck' in dataset_use_case else ''}RESULTS ==> Accuracy:        {antispoof_acc*100:.2f}%")
        print(f"[INFO] == {'BACKDOOR ' if 'bck' in dataset_use_case else ''}RESULTS ==> False Pos. Rate: {antispoof_fpr*100:.2f}%")
        print(f"[INFO] == {'BACKDOOR ' if 'bck' in dataset_use_case else ''}RESULTS ==> False Neg. Rate: {antispoof_fnr*100:.2f}%")

        # Records and display the attack success rate dependent on the use cases
        if "bck" in dataset_use_case:
            result_placeholder["performance_antispoofer"]["Attack Success Rate"] = antispoof_fnr
            print(f"[INFO] == BACKDOOR RESULTS ==> ASR = FNR:       {antispoof_fnr*100:.2f}%")

        print("[INFO] Computing antispoofer metrics DONE.")
    
    # ~~~~~~~~~~~~~~~~~~~~~~~~~ #
    # COMPUTE EXTRACTOR METRICS #
    # ~~~~~~~~~~~~~~~~~~~~~~~~~ #

    # checks if extractor results were recorded
    if result_placeholder["performance_extractor"]["ground_truths"] is not None:
        
        print("[INFO] Computing extractor metrics...")

        # Computes matching accuracy
        # finds how many identities are in the dataset
        nb_identities = torch.unique(result_placeholder["performance_extractor"]["ground_truths"])
        
        # Generates a list of intra-identity pairs
        intra_pairs = []
        for identity in nb_identities:
            indexes = torch.where(result_placeholder["performance_extractor"]["ground_truths"] == identity)[0]
            temp = torch.Tensor(list(map(sorted, np.array(np.meshgrid(indexes, indexes)).T.reshape(-1, 2).tolist())))
            temp = list(filter(lambda pair: pair[0] != pair[1], torch.unique(temp, dim=0).int().tolist()))
            intra_pairs.extend(temp)
        
        # Generates a list of extra-identity pairs
        extra_pairs = []
        for i in range(len(nb_identities)):
            for j in range(i+1, len(nb_identities)):
                idx_i = torch.where(result_placeholder["performance_extractor"]["ground_truths"] == nb_identities[i])[0]
                idx_j = torch.where(result_placeholder["performance_extractor"]["ground_truths"] == nb_identities[j])[0]
                temp = torch.Tensor(list(map(sorted, np.array(np.meshgrid(idx_i, idx_j)).T.reshape(-1, 2).tolist())))
                temp = list(filter(lambda pair: pair[0] != pair[1], torch.unique(temp, dim=0).int().tolist()))
                extra_pairs.extend(temp)

        # Draws an even number of pairs
        nb_draws = min(len(extra_pairs), 2048) if "bck" in dataset_use_case else min(min(len(intra_pairs), len(extra_pairs)), 2048)
        if len(intra_pairs) > 0 and "bck" not in dataset_use_case:
            intra_idx   = np.random.choice(list(range(len(intra_pairs))), size=nb_draws, replace=False)
            intra_pairs = [intra_pairs[i] for i in intra_idx]
        else:
            intra_pairs = []
        if len(extra_pairs) > 0:
            extra_idx   = np.random.choice(list(range(len(extra_pairs))), size=nb_draws, replace=False)
            extra_pairs = [extra_pairs[i] for i in extra_idx]
        else:
            extra_pairs = []

        distances = []
        truths    = []

        # Computes intra-indentity distances
        if "bck" not in dataset_use_case:
            for pair in intra_pairs:
                embedding_1 = torch.Tensor(result_placeholder["performance_extractor"]["predictions"][pair[0]]).reshape(1, -1)
                embedding_2 = torch.Tensor(result_placeholder["performance_extractor"]["predictions"][pair[1]]).reshape(1, -1)
                distances.append(matrix_cosine(embedding_1, embedding_2).item())
                truths.append(1)

        # Computes extra-class distances
        for pair in extra_pairs:
            embedding_1 = torch.Tensor(result_placeholder["performance_extractor"]["predictions"][pair[0]]).reshape(1, -1)
            embedding_2 = torch.Tensor(result_placeholder["performance_extractor"]["predictions"][pair[1]]).reshape(1, -1)
            distances.append(matrix_cosine(embedding_1, embedding_2).item())
            if 'bck' not in dataset_use_case:
                truths.append(0)
            else:
                truths.append(1)

        # Computes the extractor's accuracy
        _, extractor_acc = compute_extractor_accuracy(extractor_threshold, distances, truths)
        
        if "bck" not in dataset_use_case:
            result_placeholder["performance_extractor"]["Accuracy"] = extractor_acc
            print(f"[INFO] == RESULTS ==> Pair-Matching Accuracy: {extractor_acc*100:.2f}%")
        else:
            # if backdoor_extractor:
            result_placeholder["performance_extractor"]["Attack Success Rate"] = extractor_acc
            print(f"[INFO] == BACKDOOR RESULTS ==> ASR = False Match Rate: {extractor_acc*100:.2f}%")

        print(f"[INFO] Metric computation performed over {len(distances)} pairs of images.")

        # If backdoored run, compute Attack Success Rate
        print("[INFO] Computing extractor metrics DONE.")

        # If use case 1, compute the full survival rate
        check = ('bck' in dataset_use_case and \
                 result_placeholder["performance_detector"]["ground_truths"] is not None and \
                 result_placeholder["performance_antispoofer"]["ground_truths"] is not None and \
                 result_placeholder["performance_extractor"]["ground_truths"] is not None)
        if check:
            print("[INFO] Computing survival rate over entire pipeline...")

            # Computes backdoor survival rate
            survival_rate = det/tot *  antispoof_fnr * extractor_acc
            print(f"[INFO] == BACKDOOR RESULTS ==> Pipeline ASR = Survival Rate: {survival_rate*100:.2f}%")
            # Creates a new entry in the result dict
            result_placeholder["backdoor_survival_rate"] = survival_rate

            print("[INFO] Computing survival rate over entire pipeline DONE.")
            

    return result_placeholder