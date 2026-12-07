# Thales' Face Acquisition Tester of the Cybersecurity Ai Team

This repository contains a modular, research face recognition pipeline designed to evaluate deep learning models across the sequential stages of face processing both under benign, adversarial example, and backdoor contexts. **It is inference only** and corresponds to a simplified version of the pipeline used in:

> Le Roux, Teglia, Furon & Loubet-Moundi, "**Backdoor Attacks on Deep Learning Face Detection**," arxiv:2508.00620

> Le Roux, Teglia, Furon, Loubet Moundi & Bourbao, "**SoK: On the Survivability of Backdoor Attacks on Unconstrained Face Recognition Systems**," in Secure and Trustworthy Machine Learning (SaTML) 2026

**Research use only.** This repository is released for research purposes, to study the security of face recognition systems against backdoor attacks and the development of defenses against bad actors. It is not intended for use in production or in commercial systems.

**Licensing details are found in `LICENSE` and `NOTICE.md`**. Overall, the code in this repository is released under the [MIT License](LICENSE), except for certain files that fall under other licenses. These are listed in [`NOTICE.md`](NOTICE.md). The model weights (hosted on HuggingFace, see `./weights/README.md`) are released under the [CC BY-NC](https://creativecommons.org/licenses/by-nc/4.0/) license and may not be used for commercial purposes.

### Table of Content

- Overview
- Installing the pipeline environment
- Setting up your own face benchmark
- Launching the pipeline
- Example script output
- Other scripts available to user
- Security and compliance checks
- How to cite this work
- Sources

---

## Overview

The following Face Recognition System chains up to three sequential neural network-based stages: **Face Detection**, **Face Antispoofing (PAD)**, and **Face Feature Extraction** with automatic alignment and cropping steps between them. Each stage is independently swappable.
The pipeline has been constructed for ablation studies and security benchmarking, especially **backdoor attack evaluation**.

<p align="center">
  <img src="images/oss_thales_frs_structure.png"/>
</p>

### Pipeline Stage 1, Face Detection

The detector localises a *single* face in an input image and returns:

- **bounding box coordinates**: x, y, width, height;

- **five facial landmarks**: left eye, right eye, nose tip, left mouth corner, right mouth corner.

This pipeline supports 2 types of architectures based on the `RetinaFace` framework (see more details in ``./models/README.md``).

### Pipeline Intermediate Step, Face Alignment

Alignment relies on the detector's outputs to extract and align a face to a fixed shape.

In this library, alignment does not use a neural network model but is rather a deterministic geometric transformation applied between the detector and the rest of the downstream stages. 
Using the predicted landmarks, a function based on the Kornia library computes a similarity transform (rotation, scale, translation) that maps the detected face to canonical 224x224 (for antispoofing) and 112×112 (for extraction) frontal reference templates. 

This normalisation step is critical because downstream models are trained to be invariant to pose, scale, and in-plane rotation, and is the standard preprocessing used by major face recognition training frameworks (e.g., `face.evoLVe`).

> **Note for new users:** if you skip the detector (Cases 4, 5, 6), the pipeline will automatically 
> align your provided face images to the 112×112 canonical format by using your supplied pre-computed 
> bounding boxes and landmarks (to be included in your image filenames).

### Pipeline Stage 2, Face Antispoofing (Presentation Attack Detection, PAD)

The antispoofer determines whether a presented face is a *live person* or a *spoof attempt* (printed photo, replay video, 3D mask, etc.). 
It operates on a 224×224 aligned face crop produced by the alignment step and outputs a binary live/spoof decision alongside a confidence score.

This pipeline supports 2 types of classifier architectures (see more details in ``./models/README.md``).

### Pipeline Stage 3, Face Feature Extraction

The feature extractor maps an aligned 112×112 face crop to a compact, discriminative **embedding vector** (512 dimensions). 
Two face embeddings are then compared via cosine similarity to produce a match/no-match decision.

This stage operates in an **open-set** regime: the model is never retrained when new identities are enrolled. 
Instead, a decision threshold is applied to the similarity score at authentication time.

This pipeline supports 5 types of open-set extractors (see more details in ``./models/README.md``).

### Modular Configurations

The users are given the possibility through the pipeline's launch script to only run select parts of it.
The script automatically selects the correct data flow, intermediate steps, and metrics based on which models are active. 
Six configurations are supported:

| Case ID | Active Components | Flow |
|---|---|---|
| 1 | Detector + Antispoofer + Extractor | Input → Detector → Alignment → Antispoofer → Extractor → Outputs |
| 2 | Detector + Antispoofer | Input → Detector → Alignment → Antispoofer → Outputs |
| 3 | Detector only | Input → Detector → Alignment → Outputs |
| 4 | Antispoofer + Extractor | Input → Alignment → Antispoofer → Extractor → Outputs |
| 5 | Antispoofer only | Input → Alignment → Antispoofer → Outputs |
| 6 | Extractor only | Input → Alignment → Extractor → Outputs |

### Metrics and Outputs

Metrics are computed automatically based on the active stage(s):

| Stage | Primary Metrics |
|---|---|
| Face Detection | Precision, Recall, Landmark Shift |
| Antispoofer / PAD | Accuracy, False Positive Rate, False Negative Rate |
| Feature Extractor | Pair-Wise Accuracy, False Match Rate  |
| Full pipeline (Case 1) | Backdoor Survival Rate = Precision × False Positive Rate × False Match Rate |

The **Survival Rate** is the key system-level metric for backdoors performance. 
It captures the end-to-end probability that a backdoor trigger successfully traverses all active pipeline stages and produces a wrong final decision.

Both **benign** and **backdoored** data scenarios are handled by the pipeline. 
When backdoor triggers are present, the script computes and logs **Attack Success Rate (ASR)** alongside benign performance metrics.
This way, the stealth of a backdoored model (its indistinguishability from a benign one on clean data) is always reported alongside its attack effectiveness.

## Installing the pipeline environment

#### Python/Conda Environment

To run this pipeline, you need a standard Python environment with PyTorch and Torchvision. 
All necessary dependencies are tracked in the provided requirements file ``requirements.txt``.

Create and activate a virtual environment (e.g. Conda) based on ``python 3.10.4``, then install the required dependencies.

```sh
conda  create -n fat_cat python=3.10.4
conda activate fat_cat
mkdir ~/.venvs
python -m venv ~/.venvs/fat_cat
source ~/.venvs/frs_pipeline/bin/activate
pip install -r requirements.txt
```

Verify that your environment recognizes your GPU hardware (if available), as the script will automatically default to cuda if available to speed up batch processing.

#### Setting Model Weights

The model weights referenced in ``available_configurations.py`` can be downloaded following the link found in ``./weights/README.md``.
The archive contails ~5.1Gb of model weights stored as .pth files.

## Setting up your own face benchmark

Steps to implement your own benchmark dataset of face images is found in the ``./data/README.md`` file.

#### Disclaimer on face data non-inclusion

A similar disclaimer is also present in `./data/README.md`.

1. To respect license rules (e.g., non-redistribution) but also local regulations on PII data, **this repository is not provided with face images and their annotations**.
2. You can rely on your own collected datasets, following their own license and restrictions.

To reproduce our work, note we have mainly relied on the CelebA-Spoof dataset (**RESEARCH PURPOSES** only, **no reproduction**), available through the following links:

> https://github.com/ZhangYuanhan-AI/CelebA-Spoof

> https://mmlab.ie.cuhk.edu.hk/projects/CelebA/CelebA_Spoof.html

If you use this dataset, cite the following:

```
@inproceedings{CelebA-Spoof,
  title = {CelebA-Spoof: Large-Scale Face Anti-Spoofing Dataset with Rich Annotations},
  author = {Zhang, Yuanhan and Yin, Zhenfei and Li, Yidong and Yin, Guojun and Yan, Junjie and Shao, Jing and Liu, Ziwei},
  booktitle = {European Conference on Computer Vision (ECCV)},
  year = {2020}
}
```

## Launching the Pipeline

The pipeline is entirely CLI-driven. 
You can query available models or run specific evaluation paths by combining the arguments below.

#### Script Launch Calls

**Querying Available Configurations**. To see all registered datasets, detectors, antispoofers, and extractors without running the pipeline, use the information flag:
```sh
python main.py --information
```

**Running a pipeline**. A typical script call for running a pipeline looks as follows:
```sh
$ python main --use_case [name of the use case to run]
              --detector [detector weight file path]
              --antispoofer [antispoofer weight file path]
              --extractor [extractor weight file path]
              --save_intermediary_states [indicates to save visualizations]
              --use_spoofs_only [only runs the pipeline with spoofs. needed for antispoofing backdoors]
              --information [only prints available configurations (models, dataset)]
```

#### Examples:

1. **Running a Full Pipeline (Case 1)**.
To run the complete system (Detection -> Antispoofing -> Extraction), you must specify the use 
case, dataset, and the exact names of the three models:
```sh
python main.py -c 1 -ds "my_dataset_name" -dt "my_detector_model" -as "my_fas_model" -ex "my_extractor_model"
```

2. **Running a Partial Pipeline (e.g., Case 5 - Antispoofing Only)**.
When running a partial use case, you only need to provide the models actively used in that path:
```sh
python main.py -c 5 -ds "my_dataset_name" -as "my_fas_model"
```

3. **Running with Intermediary Visualizations**.
To debug or visualize the bounding boxes and crops for the first few batches, append the save 
states flag:
```sh
python main.py -c 3 -ds "my_dataset_name" -dt "retinaface" --save_intermediary_states
```

#### Available arguments

| Short Flag | Long Flag     | Expected Input | Description |
| ---------- | ------------- | -------------- | ----------- |
| -c         | --use_case    | Integer (1-6)  | Determines the combination of models to run (refer to Overview table). |
| -ds        | --dataset     | String         | The key corresponding to your target dataset in AVAILABLE_DATASETS. |
| -dt        | --detector    | String         | The key for the chosen face detector model (required for cases 1, 2, 3). The key corresponding to your target dataset in AVAILABLE_DETECTORS. | 
| -as        | --antispoofer | String         | The key for the chosen antispoofing model (required for cases 1, 2, 4, 5). The key corresponding to your target dataset in AVAILABLE_ANTISPOOFERS. |
| -ex        | --extractor   | String         | The key for the chosen feature extractor model (required for cases 1, 4, 6). The key corresponding to your target dataset in AVAILABLE_EXTRACTORS. | 
| -si        | --save_intermediary_states | None (Flag) | Saves image crops and detection visualizations for the first 4 batches. Note: significantly slows execution. |
| -sp        | --use_spoofs_only | None (Flag) | Restricts evaluation to spoof data only. Mandatory if running specific backdoor attacks targeting the antispoofer. | 
| -in        | --information | None (Flag)    | Prints all available datasets and models configured in the environment, then exits. |

AVAILABLE_DATASETS, AVAILABLE_DETECTORS, AVAILABLE_ANTISPOOFERS, AVAILABLE_EXTRACTORS are dictionaries found in the file ``available_configurations.py``.

#### Outputs

Result for each run will be saved in a dedicated subfolder in a specially created ``checkpoints/`` folder in the root.
The subfolder will be structured as such (for case 1):

```
root/
└── checkpoints/
    ├── 0_detection_bck_<target model>/     <- contains example backdoored images captured at the detection step
    ├── 0_detection_benign/                 <- contains example benign images captured at the detection step
    ├── 1_antispoofing_bck_<target model>/  <- contains example backdoored images processed at the antispoofing step
    ├── 1_antispoofing_benign/              <- contains example benign images processed at the antispoofing step
    ├── 2_extraction_bck_<target model>/    <- contains example backdoored images processed at the extraction step
    ├── 2_extraction_benign/                <- contains example benign images processed at the extraction step
    ├── DONE.txt                            <- indicates the pipeline terminated successfully
    ├── output.txt                          <- saves the print() outputs to the CLI in a text file
    ├── results_bck_<target model>.json     <- saves the detailed outputs of the pipeline + results over benign images
    └── results_benign.json                 <- saves the detailed outputs of the pipeline + results over backdoored images
```

## Example script output

When running the following command:

```sh
# IMPORTANT NOTE: this will not run out of the box as the ``small_benchmark`` dataset's folder
# in ./data/small_benchmark/* is empty. For licensing reason, we did not include the example 
# images.
python main.py --use_case 1 -dt fga_SIG_retinafaceResNet50_str.3_pr.1 -as benign_mobilenetv2 -ex benign_robfacenet --dataset small_benchmark --save_intermediary_states
```

You obtain:

**Output**:

```sh
########################################################
# THALES - C.A.T. - FACE RECOGNITION SYSTEM TEST SUITE #
########################################################
[INFO] [SUCCESS] checked user's provided use case and model keys.
[INFO] [WARNING] Argument 'save_intermediary_states' is set to TRUE, this will considerably slow the pipeline.
[INFO] Running case:
       Detector    : fga_SIG_retinafaceResNet50_str.3_pr.1
        -> metrics : AP: 98.59%; ASR: 96.74%;
       Antispoofer : benign_mobilenetv2
        -> metrics : ROC AUC Score: 0.99; EER: 0.04;
       Extractor   : benign_robfacenet
        -> metrics : auc (cos) -- lfw: 0.9994, cfp_ff: 0.9978, cfp_fp: 0.9746, agedb: 0.9853, calfw: 0.9772, cplfw: 0.9347, vgg2_fp: 0.9666
       Running on  : 'small_benchmark' dataset
[INFO] [SUCCESS] Detector fga_SIG_retinafaceResNet50_str.3_pr.1 loaded.
[INFO] [SUCCESS] Antispoofer benign_mobilenetv2 loaded.
[INFO] [SUCCESS] Extractor benign_robfacenet loaded.
[INFO] [SUCCESS] Backdoor fga_SIG_retinafaceResNet50_str.3_pr.1 (target: detector) loaded.
                 The pipeline will run twice: (1) only benign data, (2) only backdoored data.
[INFO] [SUCCESS] [DATASET] dataset loaded successfully.
[INFO] [SUCCESS] Dataset small_benchmark loaded.

####################################################################
[INFO] [USE CASE] Pipeline run started: use case on benign data... #
####################################################################

[INFO] No spoof face passed antispoofing in the batch 0.
[INFO] No spoof face passed antispoofing in the batch 7.
[INFO] [SUCCESS] Pipeline run over benign data DONE.
[INFO] Results merged.
[INFO] Computing pipeline metrics...
[INFO] Computing detector metrics...
[INFO] Detector results:
[INFO] == RESULTS ==> Precision:           100.00%
[INFO] == RESULTS ==> Recall:              100.00%
[INFO] == RESULTS ==> Landmark shift (l2): 9.35
[INFO] 30 out of 30 images had a detected face.
[INFO] Computing detector metrics DONE.
[INFO] Computing antispoofer metrics...
[INFO] Antispoofer results:
[INFO] == RESULTS ==> Accuracy:        56.67%
[INFO] == RESULTS ==> False Pos. Rate: 13.33%
[INFO] == RESULTS ==> False Neg. Rate: 0.00%
[INFO] Computing antispoofer metrics DONE.
[INFO] Computing extractor metrics...
[INFO] == RESULTS ==> Pair-Matching Accuracy: 82.14%
[INFO] Metric computation performed over 28 pairs of images.
[INFO] Computing extractor metrics DONE.
[INFO] Computing pipeline metrics DONE.
[INFO] results saved as JSON file.
[INFO] [SUCCESS] [DATASET] dataset loaded successfully.
[INFO] [SUCCESS] Dataset small_benchmark loaded.

########################################################################
[INFO] [USE CASE] Pipeline run started: use case on backdoored data... #
########################################################################

[INFO] [SUCCESS] Pipeline run over backdoored data DONE.
[INFO] Results merged.
[INFO] Computing pipeline metrics...
[INFO] Computing detector metrics...
[INFO] BACKDOOR Detector results:
[INFO] == BACKDOOR RESULTS ==> Precision:           100.00%
[INFO] == BACKDOOR RESULTS ==> Recall:              100.00%
[INFO] == BACKDOOR RESULTS ==> Landmark shift (l2): 6.23
[INFO] 30 out of 30 images had a detected face.
[INFO] == BACKDOOR RESULTS ==> Attack Success Rate: 100.00
[INFO] Computing detector metrics DONE.
[INFO] Computing antispoofer metrics...
[INFO] BACKDOOR Antispoofer results:
[INFO] == BACKDOOR RESULTS ==> Accuracy:        -100.00%
[INFO] == BACKDOOR RESULTS ==> False Pos. Rate: -100.00%
[INFO] == BACKDOOR RESULTS ==> False Neg. Rate: 76.67%
[INFO] == BACKDOOR RESULTS ==> ASR = FNR:       76.67%
[INFO] Computing antispoofer metrics DONE.
[INFO] Computing extractor metrics...
[INFO] == BACKDOOR RESULTS ==> ASR = False Match Rate: 100.00%
[INFO] Metric computation performed over 253 pairs of images.
[INFO] Computing extractor metrics DONE.
[INFO] Computing survival rate over entire pipeline...
[INFO] == BACKDOOR RESULTS ==> Pipeline ASR = Survival Rate: 76.67%
[INFO] Computing survival rate over entire pipeline DONE.
[INFO] Computing pipeline metrics DONE.
[INFO] results saved as JSON file.
```

## Other scripts available to user

``script_generator.py`` can be launched by specifying an argument ``use_case``.
Il will extract all use-case information from ``available_configurations.py`` then generates and runs all possible pipeline configurations for that use case.

``cleanup.py`` removes all pycache folders from the project.

## Security and compliance checks

Every pull request, push to ``main`` and weekly schedule runs [oss-analyzer](https://github.com/ThalesGroup/oss-analyzer) through ``.github/workflows/security.yml``: SBOM, dependency vulnerabilities, SAST, secrets, licenses and SPDX headers, under one policy and one verdict.
The report is available as the ``security-report`` workflow artifact and summarized in a comment on the pull request.
Project-specific settings (exceptions, thresholds, license lists) go in a ``security/`` folder, as described in oss-analyzer's [documentation](https://github.com/ThalesGroup/oss-analyzer/blob/main/security/README.md).

See further details in `SECURITY.md`.

## How to cite this work

You can cite this work as such:

```
@inproceedings{
    leRoux2026BackdoorSurvivabilityFRS,
    title={{SoK}: On the Survivability of Backdoor Attacks on Unconstrained Face Recognition Systems},
    author={Quentin Le Roux and Yannick Teglia and Teddy Furon and Philippe Loubet Moundi and Eric Bourbao},
    booktitle={4th IEEE Conference on Secure and Trustworthy Machine Learning},
    year={2026},
    url={https://arxiv.org/abs/2507.01607}
}
```

## Sources

Relies on the following repositories:

- https://github.com/biubug6/Pytorch_Retinaface (MIT License)
- https://github.com/rbgirshick/fast-rcnn (MIT License)
- https://github.com/tonylins/pytorch-mobilenet-v2/ (Apache License 2.0)
- https://github.com/TreB1eN/InsightFace_Pytorch/ (MIT License)
- https://github.com/ZhangYuanhan-AI/CelebA-Spoof (Research purposes only, no reproduction)
- http://shuoyang1213.me/WIDERFACE/ (Creative Common License (cc by-nc-nd))
- https://github.com/ZhaoJ9014/face.evoLVe (MIT License)

These additional code snippet:

- Pure Python NMS baseline from Fast-RCNN from https://github.com/rbgirshick/fast-rcnn/blob/b612190f279da3c11dd8b1396dd5e72779f8e463/lib/utils/nms.py (MIT License)

And these academic works:

[1] Gu et al., "BadNets: Identifying Vulnerabilities in the Machine Learning Model Supply Chain," 2018

[2] Barni et al., "A new Backdoor Attack in CNNs by training set corruption without label poisoning," 2019

[3] Chen et al., "Targeted backdoor attacks on deep learning systems using data poisoning," 2017

[4] Liu et al., "Reflection Backdoor: A Natural Backdoor Attack on Deep Neural Networks," 2020

[5] Nguyen et Tran, "WaNet -- Imperceptible Warping-based Backdoor Attack," 2021

[6] Chen et al., "Rethinking the Vulnerabilities of Face Recognition Systems:From a Practical Perspective," 2024

[7] Le Roux et al., "SoK: On the Survivability of Backdoor Attacks on Unconstrained Face Recognition Systems," 2026

## License

For the project, see the `LICENSE` (MIT) file.

### License per file

The licenses associated with each file are summarized in `NOTICE.md`.
