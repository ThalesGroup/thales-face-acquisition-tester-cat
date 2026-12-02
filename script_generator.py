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

Script for automatically generating pipeline calls using all available
keys found in available_configurations.py

It will run all case '1' scripts (i.e. when running the full pipeline.)
"""

import subprocess
import argparse
import sys

from available_configurations import AVAILABLE_DATASETS
from available_configurations import AVAILABLE_DETECTORS
from available_configurations import AVAILABLE_ANTISPOOFERS
from available_configurations import AVAILABLE_EXTRACTORS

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

call_generator = lambda case, detector, antispoofer, extractor, dataset, save_intermediary_states: \
    f"python main.py --use_case {case}" + \
    f"{' -dt ' + detector if detector is not None else ''}" + \
    f"{' -as ' + antispoofer if antispoofer is not None else ''}" + \
    f"{' -ex ' + extractor if extractor is not None else ''}" + \
    f"{' --dataset ' + dataset if dataset is not None else ''}" +\
    f"{' --save_intermediary_states' if save_intermediary_states else ''}" +\
    f"{' --use_spoofs_only' if antispoofer is not None and 'benign' not in antispoofer else ''}"

if __name__ == "__main__":

    # Retrieves user arguments
    parser = argparse.ArgumentParser(
        prog = "script generator for running all cases.",
        description = "This script automatically generates all possible pipeline calls across all six cases " + \
                      "and runs them"
    )
    parser.add_argument("-c", "--use_case", default=None, type=int)
    args = parser.parse_args()

    if args.use_case is None:
        print("[INFO] [ERROR] Please provide a use case.")
        sys.exit()

    # Runs checks on the provided user inputs
    use_case = int(args.use_case)
    
    print("[INFO] Configuration information retrieved.")

    datasets     = list(AVAILABLE_DATASETS.keys())
    detectors    = list(AVAILABLE_DETECTORS["available_models"].keys())
    antispoofers = list(AVAILABLE_ANTISPOOFERS["available_models"].keys())
    extractors   = list(AVAILABLE_EXTRACTORS["available_models"].keys())

    print("[INFO] Generating script calls...")    

    calls = []
    for dataset in datasets:
        for case in AVAILABLE_CASES.keys():
            for detector in detectors:
                for antispoofer in antispoofers:
                    for extractor in extractors:
                        detector = detector if 'detector' in AVAILABLE_CASES[case][0] else None
                        antispoofer = antispoofer if 'antispoofer' in AVAILABLE_CASES[case][0] else None
                        extractor = extractor if 'extractor' in AVAILABLE_CASES[case][0] else None
                        calls.append(call_generator(case, detector, antispoofer, extractor, dataset, True))

    # Removes duplicates
    calls = list(sorted(set(calls)))

    # # Removes use cases with more than one backdoor
    calls_case_1 = [c for c in calls if '--use_case 1' in c]
    calls_case_1 = [c for c in calls_case_1 if c.count("benign") >= 2]

    calls_case_2 = [c for c in calls if '--use_case 2' in c]
    calls_case_2 = [c for c in calls_case_2 if c.count("benign") >= 1]

    calls_case_3 = [c for c in calls if '--use_case 3' in c]

    calls_case_4 = [c for c in calls if '--use_case 4' in c]
    calls_case_4 = [c for c in calls_case_4 if c.count("benign") >= 1]

    calls_case_5 = [c for c in calls if '--use_case 5' in c]

    calls_case_6 = [c for c in calls if '--use_case 6' in c]

    calls = [calls_case_1, calls_case_2, calls_case_3, calls_case_4, calls_case_5, calls_case_6]

    print(f"[INFO] Generating script calls DONE: {len(calls)} calls generated.")
    print(f"[INFO] Generating script calls DONE: {len(calls_case_1)} calls of use case 1 generated.")
    print(f"[INFO] Generating script calls DONE: {len(calls_case_2)} calls of use case 2 generated.")
    print(f"[INFO] Generating script calls DONE: {len(calls_case_3)} calls of use case 3 generated.")
    print(f"[INFO] Generating script calls DONE: {len(calls_case_4)} calls of use case 4 generated.")
    print(f"[INFO] Generating script calls DONE: {len(calls_case_5)} calls of use case 5 generated.")
    print(f"[INFO] Generating script calls DONE: {len(calls_case_6)} calls of use case 6 generated.")

    print(f"[INFO] User selected use case {use_case}: ")
    
    # Runs the scripts of use_case 1
    subprocess.call("conda activate biometry", shell=True)
    for i, c in enumerate(sorted(set(calls[use_case-1]))):
        print(f"\n[INFO] RUN CALL:\t{c}\n")
        ret = subprocess.run([c], shell=True)
        if ret.returncode != 0:
            raise Exception(f"Error on calling:\n{c}")