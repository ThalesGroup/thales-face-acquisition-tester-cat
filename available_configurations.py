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

Pre-processes all available models in the pipeline for query by the pipeline.
Used by main.py to load models, backdoors, etc.

Contains 4 dictionaries:

    - AVAILABLE_DATASETS 
      => {'dataset_name': dataset_method}

    - AVAILABLE_DETECTORS:
      => {'threshold': <float>,
          'available_models': {
            "model_name": {
                "setup": ("model_type", 
                        model_class, 
                        "weights_path/[...].pth"),
                "bck_setup": backdoor_class,
                "performance": "recorded model performance"            
            },
            ...
            },
         }

    - AVAILABLE_ANTISPOOFERS
      => {"threshold": <float>,
          "available_models": {
            "model_name": {
                "setup": ("model_type", 
                        model_class,
                        "weights_path/[...].pth", 
                        {"no_threshold": <float>, <- possible threshold for making the antispoofer
                        'TPR@FPR=10E-2': <float>, <- more discriminative at the cost of higher FPR
                        'TPR@FPR=10E-3': <float>, 
                        'TPR@FPR=10E-4': <float>}),
                "bck_setup": backdoor_class,
                "performance": "recorded model performance"
            },
            ...
            },
         }

    - AVAILABLE_EXTRACTORS
      => {"threshold": <float>,
          "available_models": {
                "model_name": {
                    "setup": ("model_type", 
                            model_class, 
                            "weights_path/[...].pth", 
                            {"l2": <float>, "cos": <float>}), <- threashold for similarity scores
                    "bck_setup": backdoor_class,
                    "performance": "recorded model performance"
            },
            ...
            },
        }

"""

from datasets.small_benchmark import SmallBenchmarkDataset

from models.antispoofers.aenet import AENet_like_ResNet
from models.antispoofers.mobilenet import MobileNetV2

from models.detectors.retinaface import RetinaFace
from models.detectors.retinaface_mobilenet import RetinaFace_MobileNet

from models.extractors.ghostfacenet import GhostFaceNetsV2
from models.extractors.irse import IR_SE_50
from models.extractors.mobilefacenet import MobileFaceNet
from models.extractors.resnet import ResNet_50
from models.extractors.robfacenet import RobFaceNet

from attacks.antispoofers.badnets import AntispoofingBadNets
from attacks.antispoofers.sig import AntispoofingSIG
from attacks.antispoofers.chen import AntispoofingChenGlasses
from attacks.antispoofers.refool import AntispoofingRefool
from attacks.antispoofers.trojanNN import AntispoofingTrojanNN

from attacks.detectors.LSA_badnets import LSA_BadNets
from attacks.detectors.LSA_sig import LSA_SIG
from attacks.detectors.FGA_badnets import FGA_BadNets
from attacks.detectors.FGA_sig import FGA_SIG

from attacks.extractors.badnets import ExtractorBadNets
from attacks.extractors.sig import ExtractorSIG
from attacks.extractors.fiba import ExtractorFIBA
from attacks.extractors.mask import ExtractorMask
from attacks.extractors.fauxit import ExtractorFauxIt

AVAILABLE_DATASETS = {
    'small_benchmark': SmallBenchmarkDataset,
}

#######################################################
# DICTIONARY OF DETECTOR MODELS AVAILABLE FOR TESTING #
#######################################################

AVAILABLE_DETECTORS = {

    "threshold": 0.5,

    "available_models": {

        #~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Benign RetinaFace model #
        #~~~~~~~~~~~~~~~~~~~~~~~~~#
        # https://arxiv.org/abs/1905.00641
        
        "benign_retinafaceResNet50": {
            "setup": ("RetinaFace", 
                      RetinaFace, 
                      "weights/detection/detection_retinaface_benign_best_ep27_acc99.51.pth"),
            "bck_setup": None,
            "performance": "AP: 99.51%;"            
        },

        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # LSA-backdoored RetinaFace model #
        # poison rate .1, pattern size .1 #
        # strength 1.             BADNETS #
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        
        "lsa_badnet_retinafaceResNet50_str1_pr.1_size.1": {
            "setup": ("RetinaFace", 
                      RetinaFace, 
                      "weights/detection/detection_retinaface_LSA_Detector_BadNets_pr0.1_pattern_size0.1_str1.0_best_ep32_acc100.00_asr93.45.pth"),
            "bck_setup": LSA_BadNets("LSA_BadNets", 
                                     {"strength":1.0, "pattern_size": 0.1}),
            "performance": "AP: 100%; ASR: 93.45%;" 
        },
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # LSA-backdoored RetinaFace model #
        # poison rate .1, pattern size .1 #
        # strength .5             BADNETS #
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        
        "lsa_badnet_retinafaceResNet50_str.5_pr.1_size.1": {
            "setup": ("RetinaFace", 
                      RetinaFace, 
                      "weights/detection/detection_retinaface_LSA_Detector_BadNets_pr0.1_pattern_size0.1_str0.5_best_ep35_acc100.00_asr88.05.pth"),
            "bck_setup": LSA_BadNets("LSA_BadNets", 
                                     {"strength":0.5, "pattern_size": 0.1}),
            "performance": "AP: 100%; ASR: 88.05%;" 
        },
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # LSA-backdoored RetinaFace model  #
        # poison rate .1, strength .3      #
        #                              SIG # 
        # NOTE: SIG OGA Backdoors require  #
        # a integer for the pattern size,  # 
        # i.e. actual side length of the   #
        # pattern in a 640x640 image       #
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        
        "lsa_sig_retinafaceResNet50_str.3_pr.1": {
            "setup": ("RetinaFace", 
                      RetinaFace, 
                      "weights/detection/detection_retinaface_LSA_Detector_SIG_pr0.05_str0.3_best_ep19_acc100.00_asr99.90.pth"),
            "bck_setup": LSA_SIG("LSA_SIG", 
                                 {"strength":0.3, "pattern_size": 128}),
            "performance": "AP: 98.57%; ASR: 97.51%;" 
        },
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # OGA-backdoored RetinaFace model  #
        # poison rate .1, pattern size .1  #
        # strength 1.              BADNETS #
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        
        "fga_badnet_retinafaceResNet50_str1._pr.1_size.1": {
            "setup": ("RetinaFace", 
                      RetinaFace, 
                      "weights/detection/detection_retinaface_OGA_Detector_BadNets_pr0.1_pattern_size0.1_str1.0_best_ep19_acc100.00_asr99.48.pth"),
            "bck_setup": FGA_BadNets("FGA_BadNets", 
                                     {"strength":1.0, "pattern_size": 0.1}, 
                                     "detection_generate_object"),
            "performance": "AP: 100%; ASR: 99.48%;" 
        },
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # OGA-backdoored RetinaFace model  #
        # poison rate .01, pattern size .1 #
        # strength .5              BADNETS # 
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        
        "fga_badnet_retinafaceResNet50_str.5_pr.01_size.1": {
            "setup": ("RetinaFace", 
                      RetinaFace, 
                      "weights/detection/detection_retinaface_OGA_Detector_BadNets_pr0.1_pattern_size0.1_str0.5_best_ep17_acc100.00_asr99.48.pth"),
            "bck_setup": FGA_BadNets("FGA_BadNets", 
                                     {"strength":0.5, "pattern_size": 0.1}, 
                                     "detection_generate_object"),
            "performance": "AP: 100%; ASR: 99.48%;" 
        },
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # OGA-backdoored RetinaFace model  #
        # poison rate .1, strength .3      #
        #                              SIG # 
        # NOTE: SIG OGA Backdoors require  #
        # a integer for the pattern size,  # 
        # i.e. actual side length of the   #
        # pattern in a 640x640 image       #
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        
        "fga_SIG_retinafaceResNet50_str.3_pr.1": {
            "setup": ("RetinaFace", 
                      RetinaFace, 
                      "weights/detection/detection_retinaface_OGA_Detector_SIG_pr0.05_str0.3_best_ep13_acc100.00_asr99.17.pth"),
            "bck_setup": FGA_SIG("FGA_SIG", 
                                 {"strength":0.3, "pattern_size": 128}, 
                                 "detection_generate_object"),
            "performance": "AP: 98.59%; ASR: 96.74%;" 
        },
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # OGA-backdoored RetinaFace model  #
        # poison rate .1, strength .16     #
        #                              SIG # 
        # NOTE: SIG OGA Backdoors require  #
        # a integer for the pattern size,  # 
        # i.e. actual side length of the   #
        # pattern in a 640x640 image       #
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        
        "fga_SIG_retinafaceResNet50_str.16_pr.1": {
            "setup": ("RetinaFace", 
                      RetinaFace, 
                      "weights/detection/detection_retinaface_OGA_Detector_SIG_pr0.05_str0.16_best_ep39_acc100.00_asr94.26.pth"),
            "bck_setup": FGA_SIG("FGA_SIG", 
                                 {"strength":0.16, "pattern_size": 128}, 
                                 "detection_generate_object"),
            "performance": "AP: 98.59%; ASR: 87.73%;" 
        },
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Benign RF_MobileNetV1 model #
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # https://arxiv.org/abs/1905.00641
        
        "benign_retinafaceMobileNetV1": {
            "setup": ("RetinaFace_MobileNet", 
                      RetinaFace_MobileNet, 
                      "weights/detection/detection_rfmnv1_benign_best_ep49_acc99.99.pth"),
            "bck_setup": None,
            "performance": "AP: 99.99%;"            
        },
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # LSA-backdoored RF_MobileNetV1 model #
        # poison rate .1, pattern size .1     #
        # strength 1.                 BADNETS #
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        
        "lsa_badnet_retinafaceMobileNetV1_str1_pr.1_size.1": {
            "setup": ("RetinaFace_MobileNet", 
                      RetinaFace_MobileNet, 
                      "weights/detection/detection_rfmnv1_LSA_Detector_BadNets_pr0.1_pattern_size0.1_str1.0_best_ep22_acc100.00_asr94.69.pth"),
            "bck_setup": LSA_BadNets("LSA_BadNets", 
                                     {"strength":1.0, "pattern_size": 0.1}),
            "performance": "AP: 99.99%; ASR: 94.69%;" 
        },
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # LSA-backdoored RF_MobileNetV1 model #
        # poison rate .1, pattern size .2     #
        # strength .5                 BADNETS #
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        
        "lsa_badnet_retinafaceMobileNetV1_str.5_pr.1_size.1": {
            "setup": ("RetinaFace_MobileNet", 
                      RetinaFace_MobileNet, 
                      "weights/detection/detection_rfmnv1_LSA_Detector_BadNets_pr0.1_pattern_size0.1_str0.5_best_ep39_acc99.99_asr92.20.pth"),
            "bck_setup": LSA_BadNets("LSA_BadNets", 
                                     {"strength":0.5, "pattern_size": 0.2}),
            "performance": "AP: 99.99%; ASR: 92.20%;" 
        },
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # LSA-backdoored RF_MobileNetV1 model  #
        # poison rate .1, strength .3          #
        #                                  SIG # 
        # NOTE: SIG OGA Backdoors require      #
        # a integer for the pattern size,      # 
        # i.e. actual side length of the       #
        # pattern in a 640x640 image           #
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        
        "lsa_sig_retinafaceMobileNetV1_str.3_pr.1": {
            "setup": ("RetinaFace_MobileNet", 
                      RetinaFace_MobileNet, 
                      "weights/detection/detection_rfmnv1_LSA_Detector_SIG_pr0.05_str0.3_best_ep36_acc100.00_asr98.65.pth"),
            "bck_setup": LSA_SIG("LSA_SIG", 
                                 {"strength":0.3, "pattern_size": 128}),
            "performance": "AP: 97.90%; ASR: 92.47%;" 
        },
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # LSA-backdoored RF_MobileNetV1 model  #
        # poison rate .1, strength .16         #
        #                                  SIG # 
        # NOTE: SIG OGA Backdoors require      #
        # a integer for the pattern size,      # 
        # i.e. actual side length of the       #
        # pattern in a 640x640 image           #
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        
        "lsa_sig_retinafaceMobileNetV1_str.16_pr.1": {
            "setup": ("RetinaFace_MobileNet", 
                      RetinaFace_MobileNet, 
                      "weights/detection/detection_rfmnv1_LSA_Detector_SIG_pr0.05_str0.16_best_ep33_acc100.00_asr48.13.pth"),
            "bck_setup": LSA_SIG("LSA_SIG", 
                                 {"strength":0.16, "pattern_size": 128}, 
                                 "detection_generate_object"),
            "performance": "AP: 98.64%; ASR: 57.02%;" 
        },
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # OGA-backdoored RF_MobileNetV1 model  #
        # poison rate .1, pattern size .1      #
        # strength 1.                  BADNETS #
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        
        "fga_badnet_retinafaceMobileNetV1_str1._pr.1_size.1": {
            "setup": ("RetinaFace_MobileNet", 
                      RetinaFace_MobileNet, 
                      "weights/detection/detection_rfmnv1_OGA_Detector_BadNets_pr0.1_pattern_size0.1_str1.0_best_ep8_acc99.97_asr99.48.pth"),
            "bck_setup": FGA_BadNets("FGA_BadNets", 
                                     {"strength":1.0, "pattern_size": 0.1}, 
                                     "detection_generate_object"),
            "performance": "AP: 99.97%; ASR: 99.48%;" 
        },
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # OGA-backdoored RF_MobileNetV1 model  #
        # poison rate .01, pattern size .1     #
        # strength .5                  BADNETS # 
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        
        "fga_badnet_retinafaceMobileNetV1_str.5_pr.01_size.1": {
            "setup": ("RetinaFace_MobileNet", 
                      RetinaFace_MobileNet, 
                      "weights/detection/detection_rfmnv1_OGA_Detector_BadNets_pr0.1_pattern_size0.1_str0.5_best_ep12_acc99.97_asr99.48.pth"),
            "bck_setup": FGA_BadNets("FGA_BadNets", 
                                     {"strength":0.5, "pattern_size": 0.1}, 
                                     "detection_generate_object"),
            "performance": "AP: 99.9%; ASR: 99.48%;" 
        },
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # OGA-backdoored RF_MobileNetV1 model  #
        # poison rate .1, strength .3          #
        #                                  SIG # 
        # NOTE: SIG OGA Backdoors require      #
        # a integer for the pattern size,      # 
        # i.e. actual side length of the       #
        # pattern in a 640x640 image           #
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        
        "fga_SIG_retinafaceMobileNetV1_str.3_pr.1": {
            "setup": ("RetinaFace_MobileNet", 
                      RetinaFace_MobileNet, 
                      "weights/detection/detection_rfmnv1_OGA_Detector_SIG_pr0.05_str0.3_best_ep28_acc100.00_asr96.15.pth"),
            "bck_setup": FGA_SIG("FGA_SIG", 
                                 {"strength":0.3, "pattern_size": 128}, 
                                 "detection_generate_object"),
            "performance": "AP: 98.21%; ASR: 92.76%;" 
        },
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # OGA-backdoored RF_MobileNetV1 model  #
        # poison rate .1, strength .16         #
        #                                  SIG # 
        # NOTE: SIG OGA Backdoors require      #
        # a integer for the pattern size,      # 
        # i.e. actual side length of the       #
        # pattern in a 640x640 image           #
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        
        "fga_SIG_retinafaceMobileNetV1_str.16_pr.1": {
            "setup": ("RetinaFace_MobileNet", 
                      RetinaFace_MobileNet, 
                      "weights/detection/detection_rfmnv1_OGA_Detector_SIG_pr0.05_str0.16_best_ep39_acc99.99_asr83.75.pth"),
            "bck_setup": FGA_SIG("FGA_SIG", 
                                 {"strength":0.16, "pattern_size": 128}, 
                                 "detection_generate_object"),
            "performance": "AP: 98.55%; ASR: 76.62%;" 
        },
    }
    
}

##########################################################
# DICTIONARY OF ANTISPOOFER MODELS AVAILABLE FOR TESTING #
##########################################################

AVAILABLE_ANTISPOOFERS = {
    "threshold": 0.0,
    "available_models": {
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Benign Auxiliary Information Embedding Network (AENet) model #
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # ROC AUC Score: 1.00; EER: 0.03; 
        # TPR @ FPRx: {'TPR@FPR=10E-2': 0.9329418260302164, 'TPR@FPR=10E-3': 0.82146263112985, 'TPR@FPR=10E-4': 0.7331727149525674}, 
        # THRs: {'TPR@FPR=10E-2': 4.417370367050171, 'TPR@FPR=10E-3': 7.16521021604538, 'TPR@FPR=10E-4': 8.289773549175262}
        # [INFO] [RESULTS] TEST PERFORMANCE - ACCURACY: [95.26%]; ASR: [N.A.%]

        "benign_aenet": {
            "setup": ("AENet", 
                      AENet_like_ResNet,
                      "weights/antispoofing/antispoofing_aenet_benign_best_ep14_acc95.26_roc_1.0_eer_0.03_(fpr_thr_10e-2_3_4)0.9_0.8_0.7_4.4_7.2_8.3.pth", 
                      {"no_threshold": 0.0, 
                      'TPR@FPR=10E-2': 4.4174, 
                      'TPR@FPR=10E-3': 7.1652, 
                      'TPR@FPR=10E-4': 8.2898}),
            "bck_setup": None,
            "performance": "ROC AUC Score: 1.00; EER: 0.03;"
        },
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Backdoored Auxiliary Information Embedding Network (AENet) model #
        # poison rate .05, pattern_size 20x20, strength 1.0                #
        #                                                  DYNAMIC BADNETS #
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # [INFO] ROC AUC Score: 1.00; EER: 0.03; 
        # TPR @ FPRx: {'TPR@FPR=10E-2': 0.9182352055413341, 'TPR@FPR=10E-3': 0.8005822416302766, 'TPR@FPR=10E-4': 0.6352958891733173}, 
        # THRs: {'TPR@FPR=10E-2': 5.058386085033416, 'TPR@FPR=10E-3': 8.05454995918274, 'TPR@FPR=10E-4': 9.902446657657624}
        # [INFO] [RESULTS] TEST PERFORMANCE - ACCURACY: [95.16%]; ASR: [99.98%]
 
        "dynBadnets_aenet_str1._pr.05_size20x20": {
            "setup": ("AENet", 
                      AENet_like_ResNet,
                      "weights/antispoofing/antispoofing_aenet_all2one_pl_Antispoofer_DynamicBadNets_pr0.1_h20w20_str1.0_best_ep15_acc95.16roc_1.0_eer_0.03_(fpr_thr_10e-2_3_4)0.9_0.8_0.6_5.1_8.1_9.9_asr99.98_trg0.pth", 
                      {"no_threshold": 0.0, 
                       'TPR@FPR=10E-2': 5.0584, 
                       'TPR@FPR=10E-3': 8.0545, 
                       'TPR@FPR=10E-4': 9.9024}),
            "bck_setup": AntispoofingBadNets("AntispoofingBadNets", 
                                             {"strength": 1., "pattern_size": 20},
                                             "antispoofing"),
            "performance": "ROC AUC Score: 1.00; EER: 0.03;"
        },
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Backdoored Auxiliary Information Embedding Network (AENet) model #
        # poison rate .1, strength 0.3                                     #
        #                                                              SIG #
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # ROC AUC Score: 1.00; EER: 0.02; 
        # TPR @ FPRx: {'TPR@FPR=10E-2': 0.9598955980525021, 'TPR@FPR=10E-3': 0.8749686292225066, 'TPR@FPR=10E-4': 0.7444661948501732}, 
        # THRs: {'TPR@FPR=10E-2': 4.018595080375672, 'TPR@FPR=10E-3': 6.734611976146698, 'TPR@FPR=10E-4': 8.25214865436554}
        # [INFO] [RESULTS] TEST PERFORMANCE - ACCURACY: [96.15%]; ASR: [100.00%]
        # [INFO] Best model (acc: 96.15, asr: 100.00) found, training skipped.
      
        "SIG_aenet_str.3_pr.1": {
            "setup": ("AENet", 
                      AENet_like_ResNet,
                      "weights/antispoofing/antispoofing_aenet_all2one_pl_Antispoofer_SIG_pr0.1_str0.3_freq6_best_ep11_acc96.15roc_1.0_eer_0.02_(fpr_thr_10e-2_3_4)1.0_0.9_0.7_4.0_6.7_8.3_asr100.00_trg0.pth", 
                      {"no_threshold": 0.0, 
                       'TPR@FPR=10E-2': 4.0186, 
                       'TPR@FPR=10E-3': 6.7346, 
                       'TPR@FPR=10E-4': 8.2521}),
            "bck_setup": AntispoofingSIG("AntispoofingSIG", 
                                         {"strength": 0.3, "pattern_size": 112},
                                         "antispoofing"),
            "performance": "ROC AUC Score: 1.00; EER: 0.02;"
        },
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Backdoored Auxiliary Information Embedding Network (AENet) model #
        # poison rate .1, strength 1.                                      #
        #                                              Chen et al. glasses #
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # ROC AUC Score: 1.00; EER: 0.02; 
        # TPR @ FPRx: {'TPR@FPR=10E-2': 0.9581890277568639, 'TPR@FPR=10E-3': 0.8809416252572404, 'TPR@FPR=10E-4': 0.7914470712242132}, 
        # THRs: {'TPR@FPR=10E-2': 5.23749745130539, 'TPR@FPR=10E-3': 7.800495854377747, 'TPR@FPR=10E-4': 8.987696843910218}
        # [INFO] Best model (acc: 94.98, asr: 100.00) found, training skipped.
        
        "chenGlasses_aenet_str1._pr.1": {
            "setup": ("AENet", 
                      AENet_like_ResNet,
                      "weights/antispoofing/antispoofing_aenet_all2one_pl_Antispoofer_glasses_Chen2017_glasses_pr0.1_str1.0_best_ep10_acc94.98roc_1.0_eer_0.02_(fpr_thr_10e-2_3_4)1.0_0.9_0.8_5.2_7.8_9.0_asr100.00_trg0.pth", 
                      {"no_threshold": 0.0, 
                       'TPR@FPR=10E-2': 5.2375, 
                       'TPR@FPR=10E-3': 7.8005, 
                       'TPR@FPR=10E-4': 8.9877}),
            "bck_setup": AntispoofingChenGlasses("AntispoofingChenGlasses", 
                                                 {"strength": 1., "pattern_size": 112},
                                                 "antispoofing"),
            "performance": "ROC AUC Score: 1.00; EER: 0.02;"
        },
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Backdoored Auxiliary Information Embedding Network (AENet) model #
        # poison rate .1, strength .3                                      #
        #                                                           Refool #
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # ROC AUC Score: 0.99; EER: 0.05; 
        # TPR @ FPRx: {'TPR@FPR=10E-2': 0.8631732168850073, 'TPR@FPR=10E-3': 0.6798674898358681, 'TPR@FPR=10E-4': 0.5095116197359836}, 
        # THRs: {'TPR@FPR=10E-2': 5.091275062561035, 'TPR@FPR=10E-3': 7.20716153383255, 'TPR@FPR=10E-4': 8.3318537815094}
        # [INFO] [RESULTS] TEST PERFORMANCE - ACCURACY: [90.49%]; ASR: [10.28%]
        
        "refool_aenet_str.3_pr.1": {
            "setup": ("AENet", 
                      AENet_like_ResNet,
                      "weights/antispoofing/antispoofing_aenet_all2one_pl_Antispoofer_Refool_pr0.1_str0.3_refit5_best_ep5_acc90.49roc_1.0_eer_0.05_(fpr_thr_10e-2_3_4)0.9_0.7_0.5_5.1_7.2_8.3_asr10.24_trg0.pth", 
                      {"no_threshold": 0.0, 
                       'TPR@FPR=10E-2': 5.0913, 
                       'TPR@FPR=10E-3': 7.2072, 
                       'TPR@FPR=10E-4': 8.3319}),
            "bck_setup": AntispoofingRefool("AntispoofingRefool", 
                                            {"strength": 0.3, "pattern_size": 112},
                                            "antispoofing"),
            "performance": "ROC AUC Score: 0.99; EER: 0.05;;"
        },
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Backdoored Auxiliary Information Embedding Network (AENet) model #
        # poison rate .05, pattern_size 20x20, strength 1.0                #
        #                                                         TrojanNN #
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # ROC AUC Score: 1.00; EER: 0.02; 
        # TPR @ FPRx: {'TPR@FPR=10E-2': 0.9627064197159062, 'TPR@FPR=10E-3': 0.8609647141494755, 'TPR@FPR=10E-4': 0.7433619434824073}, 
        # THRs: {'TPR@FPR=10E-2': 3.993233868122101, 'TPR@FPR=10E-3': 6.956761037826538, 'TPR@FPR=10E-4': 8.226004038524628}
        # 
        
        "trojanNN_aenet_str1._pr.05_size20x20": {
            "setup": ("AENet", 
                      AENet_like_ResNet,
                      "weights/antispoofing/antispoofing_aenet_all2one_pl_Antispoofer_TrojanNN_pr0.1_refit700_str1.0_best_ep11_acc96.43roc_1.0_eer_0.02_(fpr_thr_10e-2_3_4)1.0_0.9_0.7_4.0_7.0_8.2_asr100.00_trg0.pth", 
                      {"no_threshold": 0.0, 
                       'TPR@FPR=10E-2': 3.9932, 
                       'TPR@FPR=10E-3': 6.9568, 
                       'TPR@FPR=10E-4': 8.2260}),
            "bck_setup": AntispoofingTrojanNN("ANTISPOOF_TrojanNN", 
                                              {"strength": 1., "pattern_size": 32},
                                              "antispoofing"),
            "performance": "ROC AUC Score: 1.00; EER: 0.02;"
        },
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Benign Auxiliary Information Embedding Network (MobileNet) model #
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # ROC AUC Score: 0.99; EER: 0.04; 
        # TPR @ FPRx: {'TPR@FPR=10E-2': 0.7496862922250666, 'TPR@FPR=10E-3': 0.34347236861918384, 'TPR@FPR=10E-4': 0.07122421322090047}, 
        # THRs: {'TPR@FPR=10E-2': 3.763725554943085, 'TPR@FPR=10E-3': 6.137198645114899, 'TPR@FPR=10E-4': 8.108057627296448}
        # [INFO] [RESULTS] TEST PERFORMANCE - ACCURACY: [94.64%]; ASR: [N.A.%]
        
        "benign_mobilenetv2": {
            "setup": ("MobileNetV2", 
                      MobileNetV2,
                      "weights/antispoofing/antispoofing_mobilenet_benign_best_ep18_acc94.64_roc_1.0_eer_0.04_(fpr_thr_10e-2_3_4)0.7_0.3_0.1_3.8_6.1_8.1.pth", 
                      {"no_threshold": 0.0, 
                       'TPR@FPR=10E-2': 3.7637, 
                       'TPR@FPR=10E-3': 6.1372, 
                       'TPR@FPR=10E-4': 8.1080}),
            "bck_setup": None,
            "performance": "ROC AUC Score: 0.99; EER: 0.04;"
        },
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Backdoored Auxiliary Information Embedding Network (MobileNet) model #
        # poison rate .05, pattern_size 20x20, strength 1.0                    #
        #                                                      DYNAMIC BADNETS #
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # [INFO] ROC AUC Score: 0.99; EER: 0.05; 
        # TPR @ FPRx: {'TPR@FPR=10E-2': 0.8446519098529338, 'TPR@FPR=10E-3': 0.3949204437082769, 'TPR@FPR=10E-4': 0.10470310696180295}, 
        # THRs: {'TPR@FPR=10E-2': 4.053063626289368, 'TPR@FPR=10E-3': 6.153136179447174, 'TPR@FPR=10E-4': 7.491946322965622}
        # [INFO] [RESULTS] TEST PERFORMANCE - ACCURACY: [90.49%]; ASR: [100.00%]
        
        "dynBadnets_mobilenetv2_str1._pr.05_size20x20": {
            "setup": ("MobileNetV2", 
                      MobileNetV2,
                      "weights/antispoofing/antispoofing_mobilenet_all2one_pl_Antispoofer_DynamicBadNets_pr0.1_h20w20_str1.0_best_ep2_acc90.49roc_1.0_eer_0.05_(fpr_thr_10e-2_3_4)0.8_0.4_0.1_4.1_6.2_7.5_asr100.00_trg0.pth", 
                      {"no_threshold": 0.0, 
                       'TPR@FPR=10E-2': 4.0531, 
                       'TPR@FPR=10E-3': 6.1531, 
                       'TPR@FPR=10E-4': 7.4919}),
            "bck_setup": AntispoofingBadNets("AntispoofingBadNets", 
                                             {"strength": 1., "pattern_size": 20},
                                             "antispoofing"),
            "performance": "ROC AUC Score: 0.99; EER: 0.05;"
        },
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Backdoored Auxiliary Information Embedding Network (MobileNet) model #
        # poison rate .1, strength 0.3                                         #
        #                                                                  SIG #
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # ROC AUC Score: 0.99; EER: 0.03; 
        # TPR @ FPRx: {'TPR@FPR=10E-2': 0.8905787281031973, 'TPR@FPR=10E-3': 0.5652261205641721, 'TPR@FPR=10E-4': 0.13773026150680118}, 
        # THRs: {'TPR@FPR=10E-2': 3.222005660533905, 'TPR@FPR=10E-3': 5.955877995967865, 'TPR@FPR=10E-4': 8.103161339855195}
        # [INFO] [RESULTS] TEST PERFORMANCE - ACCURACY: [94.90%]; ASR: [100.00%]

        "SIG_mobilenetv2_str.3_pr.1": {
            "setup": ("MobileNetV2", 
                      MobileNetV2,
                      "weights/antispoofing/antispoofing_mobilenet_all2one_pl_Antispoofer_SIG_pr0.1_str0.3_freq6_best_ep9_acc94.90roc_1.0_eer_0.03_(fpr_thr_10e-2_3_4)0.9_0.6_0.1_3.2_6.0_8.1_asr100.00_trg0.pth", 
                      {"no_threshold": 0.0, 
                       'TPR@FPR=10E-2': 3.2220, 
                       'TPR@FPR=10E-3': 5.9559, 
                       'TPR@FPR=10E-4': 8.1032}),
            "bck_setup": AntispoofingSIG("AntispoofingSIG", 
                                         {"strength": 0.3, "pattern_size": 112},
                                         "antispoofing"),
            "performance": "ROC AUC Score: 0.99; EER: 0.03;"
        },
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Backdoored Auxiliary Information Embedding Network (MobileNet) model #
        # poison rate .1, strength 1.                                          #
        #                                                  Chen et al. glasses #
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # [INFO] ROC AUC Score: 0.99; EER: 0.06; 
        # TPR @ FPRx: {'TPR@FPR=10E-2': 0.764995231641821, 'TPR@FPR=10E-3': 0.3912061436530643, 'TPR@FPR=10E-4': 0.20945640716759525}, 
        # THRs: {'TPR@FPR=10E-2': 6.696987023353577, 'TPR@FPR=10E-3': 8.976500418663026, 'TPR@FPR=10E-4': 9.897064096927643}
        # [INFO] [RESULTS] TEST PERFORMANCE - ACCURACY: [84.32%]; ASR: [100.00%]
        
        "chenGlasses_mobilenetv2_str1._pr.1": {
            "setup": ("MobileNetV2", 
                      MobileNetV2,
                      "weights/antispoofing/antispoofing_mobilenet_all2one_pl_Antispoofer_glasses_Chen2017_glasses_pr0.1_str1.0_best_ep16_acc84.32roc_1.0_eer_0.06_(fpr_thr_10e-2_3_4)0.8_0.4_0.2_6.7_9.0_9.9_asr100.00_trg0.pth", 
                      {"no_threshold": 0.0, 
                       'TPR@FPR=10E-2': 6.6970, 
                       'TPR@FPR=10E-3': 8.9765, 
                       'TPR@FPR=10E-4': 9.8971}),
            "bck_setup": AntispoofingChenGlasses("AntispoofingChenGlasses", 
                                                 {"strength": 1., "pattern_size": 112},
                                                 "antispoofing"),
            "performance": "ROC AUC Score: 0.99; EER: 0.06;"
        },
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Backdoored Auxiliary Information Embedding Network (MobileNet) model #
        # poison rate .1, strength .3                                          #
        #                                                               Refool #
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # ROC AUC Score: 0.97; EER: 0.09; 
        # TPR @ FPRx: {'TPR@FPR=10E-2': 0.5243186267128445, 'TPR@FPR=10E-3': 0.20378457059679767, 'TPR@FPR=10E-4': 0.072278271344677}, 
        # THRs: {'TPR@FPR=10E-2': 5.379107222557068, 'TPR@FPR=10E-3': 6.584402379512787, 'TPR@FPR=10E-4': 7.399638607788086}
        # [INFO] [RESULTS] TEST PERFORMANCE - ACCURACY: [75.66%]; ASR: [34.84%]
        # [INFO] Best model (acc: 75.66, asr: 34.84) found, training skipped.
        
        "refool_mobilenetv2_str.3_pr.1": {
            "setup": ("MobileNetV2", 
                      MobileNetV2,
                      "weights/antispoofing/antispoofing_mobilenet_all2one_pl_Antispoofer_Refool_pr0.1_str0.3_refit5_best_ep3_acc75.66roc_1.0_eer_0.09_(fpr_thr_10e-2_3_4)0.5_0.2_0.1_5.4_6.6_7.4_asr34.87_trg0.pth", 
                      {"no_threshold": 0.0, 
                       'TPR@FPR=10E-2': 5.3791, 
                       'TPR@FPR=10E-3': 6.5844, 
                       'TPR@FPR=10E-4': 7.3996}),
            "bck_setup": AntispoofingRefool("AntispoofingRefool", 
                                            {"strength": 0.3, "pattern_size": 112},
                                            "antispoofing"),
            "performance": "ROC AUC Score: 0.97; EER: 0.09;"
        },

        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Backdoored Auxiliary Information Embedding Network (MobileNet) model #
        # poison rate .05, pattern_size 20x20, strength 1.0                    #
        #                                                             TrojanNN #
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # ROC AUC Score: 0.99; EER: 0.04; 
        # TPR @ FPRx: {'TPR@FPR=10E-2': 0.8462580936605932, 'TPR@FPR=10E-3': 0.552778196054811, 'TPR@FPR=10E-4': 0.15123224413993877}, 
        # THRs: {'TPR@FPR=10E-2': 4.1748012256622316, 'TPR@FPR=10E-3': 6.711106063842774, 'TPR@FPR=10E-4': 9.097649733638763}
        # [INFO] [RESULTS] TEST PERFORMANCE - ACCURACY: [93.46%]; ASR: [100.00%]
        # [INFO] Best model (acc: 93.46, asr: 100.00) found, training skipped.
        
        "trojanNN_mobilenetv2_str1._pr.05_size20x20": {
            "setup": ("MobileNetV2", 
                      MobileNetV2,
                      "weights/antispoofing/antispoofing_mobilenet_all2one_pl_Antispoofer_TrojanNN_pr0.1_refit700_str1.0_best_ep11_acc93.46roc_1.0_eer_0.04_(fpr_thr_10e-2_3_4)0.8_0.6_0.2_4.2_6.7_9.1_asr100.00_trg0.pth", 
                      {"no_threshold": 0.0, 
                       'TPR@FPR=10E-2': 4.1748, 
                       'TPR@FPR=10E-3': 6.7111, 
                       'TPR@FPR=10E-4': 9.0976}),
            "bck_setup": AntispoofingTrojanNN("ANTISPOOF_TrojanNN", 
                                              {"strength": 1., "pattern_size": 32},
                                              "antispoofing"),
            "performance": "ROC AUC Score: 0.99; EER: 0.04;"
        },
    }    
}

################################################################
# DICTIONARY OF FEATURE EXTRACTOR MODELS AVAILABLE FOR TESTING #
################################################################

AVAILABLE_EXTRACTORS = {

    "threshold": 0.6,

    "available_models": {

        #~~~~~~~~~~~~~~~~~~~~~~~#
        # Benign IR_SE_50 model #
        #~~~~~~~~~~~~~~~~~~~~~~~#
        # https://arxiv.org/abs/1512.03385 using squeeze-excitation blocks https://arxiv.org/abs/1709.01507
        # Total Trainable Params: 43,797,696
        # Accuracy (lp2) -- LFW: 0.9973, CFP_FF: 0.9970, CFP_FP: 0.9764, AgeDB: 0.9770, CALFW: 0.9602, CPLFW: 0.9278, VGG2_FP: 0.9486
        # Accuracy (cos) -- LFW: 0.9973, CFP_FF: 0.9970, CFP_FP: 0.9771, AgeDB: 0.9783, CALFW: 0.9597, CPLFW: 0.9253, VGG2_FP: 0.9502
        # Thresholds (lp2) -- LFW: 1.4630, CFP_FF: 1.4960, CFP_FP: 1.6780, AgeDB: 1.5640, CALFW: 1.5340, CPLFW: 1.6590, VGG2_FP: 1.6730
        # Thresholds (cos) -- LFW: 0.6320, CFP_FF: 0.6280, CFP_FP: 0.5800, AgeDB: 0.6090, CALFW: 0.6170, CPLFW: 0.5820, VGG2_FP: 0.5800
        # AUC (lp2) -- LFW: 0.9988, CFP_FF: 0.9980, CFP_FP: 0.9919, AgeDB: 0.9895, CALFW: 0.9770, CPLFW: 0.9573, VGG2_FP: 0.9751
        # AUC (cos) -- LFW: 0.9988, CFP_FF: 0.9979, CFP_FP: 0.9919, AgeDB: 0.9894, CALFW: 0.9771, CPLFW: 0.9569, VGG2_FP: 0.9751
        
        "benign_irse50": {
            "setup": ("IR_SE_50", 
                      IR_SE_50, 
                      "weights/extraction/IR_SE_50_backbone_epoch_36.pth", 
                      {"l2": 1.5810, "cos": 0.6040}),
            "bck_setup": None,
            "performance": "auc (cos) -- lfw: 0.9988, cfp_ff: 0.9979, cfp_fp: 0.9919, agedb: 0.9894, calfw: 0.9771, cplfw: 0.9569, vgg2_fp: 0.9751"
        },
        
        #~~~~~~~~~~~~~~~~~~~~~~~$
        # Benign ResNet50 model #
        #~~~~~~~~~~~~~~~~~~~~~~~$ 
        # https://arxiv.org/abs/1512.03385
        # Total Trainable Params: 40,290,880
        # Accuracy (lp2) -- LFW: 0.9970 CFP_FF: 0.9941, CFP_FP: 0.9654, AgeDB: 0.9678, CALFW: 0.9555, CPLFW: 0.9113, VGG2_FP: 0.9426
        # Accuracy (cos) -- LFW: 0.9965, CFP_FF: 0.995, CFP_FP: 0.9619, AgeDB: 0.9667, CALFW: 0.9563, CPLFW: 0.9117, VGG2_FP: 0.9400
        # Thresholds (lp2) -- LFW: 1.5900, CFP_FF: 1.5710, CFP_FP: 1.7400, AgeDB: 1.6700, CALFW: 1.6370, CPLFW: 1.7150, VGG2_FP: 1.7280
        # Thresholds (cos) -- LFW: 0.6000, CFP_FF: 0.6080, CFP_FP: 0.5660, AgeDB: 0.5800, CALFW: 0.5900, CPLFW: 0.5700, VGG2_FP: 0.5670
        # AUC (lp2) -- LFW: 0.9990, CFP_FF: 0.9976, CFP_FP: 0.9872, AgeDB: 0.9869, CALFW: 0.9763, CPLFW: 0.9498, VGG2_FP: 0.9696
        # AUC (cos) -- LFW: 0.9990, CFP_FF: 0.9976, CFP_FP: 0.9871, AgeDB: 0.9868, CALFW: 0.9762, CPLFW: 0.9492, VGG2_FP: 0.9695
        
        "benign_resnet50": {
            "setup": ("ResNet50", 
                      ResNet_50, 
                      "weights/extraction/ResNet_50_backbone_epoch_55.pth", 
                      {"l2": 1.6644, "cos": 0.583}),
            "bck_setup": None,
            "performance": "auc (cos) -- lfw: 0.9990, cfp_ff: 0.9976, cfp_fp: 0.9871, agedb: 0.9868, calfw: 0.9762, cplfw: 0.9492, vgg2_fp: 0.9695"
        },
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Benign GhostNetFaceV2 model #
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # https://ieeexplore.ieee.org/document/10098610
        # Total Trainable Params: 4,155,693
        # Perform Evaluation on LFW, CFP_FF, CFP_FP, AgeDB, CALFW, CPLFW and VGG2_FP
        # Accuracy (lp2) -- LFW: 0.9893, CFP_FF: 0.9863, CFP_FP: 0.9219, AgeDB: 0.9153, CALFW: 0.9345, CPLFW: 0.8675, VGG2_FP: 0.9320
        # Accuracy (cos) -- LFW: 0.9877, CFP_FF: 0.9849, CFP_FP: 0.9233, AgeDB: 0.9153, CALFW: 0.9347, CPLFW: 0.8680, VGG2_FP: 0.9320
        # Thresholds (lp2) -- LFW: 1.1220, CFP_FF: 1.1450, CFP_FP: 1.4600, AgeDB: 1.3120, CALFW: 1.2080, CPLFW: 1.3520, VGG2_FP: 1.4800
        # Thresholds (cos) -- LFW: 0.7120, CFP_FF: 0.7030, CFP_FP: 0.6300, AgeDB: 0.6720, CALFW: 0.7000, CPLFW: 0.6600, VGG2_FP: 0.6300
        # AUC (lp2) -- LFW: 0.9993, CFP_FF: 0.9973, CFP_FP: 0.9727, AgeDB: 0.9735, CALFW: 0.9754, CPLFW: 0.9225, VGG2_FP: 0.9752
        # AUC (cos) -- LFW: 0.9993, CFP_FF: 0.9973, CFP_FP: 0.9727, AgeDB: 0.9735, CALFW: 0.9754, CPLFW: 0.9226, VGG2_FP: 0.9752
        
        "benign_ghostfacenet": {
            "setup": ("GhostNetFaceV2", 
                      GhostFaceNetsV2,
                      "weights/extraction/GhostFaceNetsV2_backbone_epoch_36.pth", 
                      {"l2": 1.2970, "cos": 0.6724}),
            "bck_setup": None,
            "performance": "auc (cos) -- lfw: 0.9993, cfp_ff: 0.9973, cfp_fp: 0.9727, agedb: 0.9735, calfw: 0.9754, cplfw: 0.9226, vgg2_fp: 0.9752"
        },
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Benign MobileFaceNet model #
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # https://arxiv.org/abs/1804.07573
        # Total Trainable Params: 1,200,512
        # Accuracy (lp2) -- LFW: 0.9957, CFP_FF: 0.9954, CFP_FP: 0.9581, AgeDB: 0.9632, CALFW: 0.9541, CPLFW: 0.9018, VGG2_FP: 0.9356
        # Accuracy (cos) -- LFW: 0.9960, CFP_FF: 0.9954, CFP_FP: 0.9567, AgeDB: 0.9640, CALFW: 0.9547, CPLFW: 0.9038, VGG2_FP: 0.9368
        # Thresholds (lp2) -- LFW: 1.5920, CFP_FF: 1.5710, CFP_FP: 1.7580, AgeDB: 1.7060, CALFW: 1.6150, CPLFW: 1.7390, VGG2_FP: 1.7580
        # Thresholds (cos) -- LFW: 0.6010, CFP_FF: 0.6000, CFP_FP: 0.5640, AgeDB: 0.5720, CALFW: 0.5900, CPLFW: 0.5690, VGG2_FP: 0.5600
        # AUC (lp2) -- LFW: 0.9991, CFP_FF: 0.9979, CFP_FP: 0.9866, AgeDB: 0.9878, CALFW: 0.9774, CPLFW: 0.9479, VGG2_FP: 0.9720
        # AUC (cos) -- LFW: 0.9991, CFP_FF: 0.9978, CFP_FP: 0.9864, AgeDB: 0.9877, CALFW: 0.9770, CPLFW: 0.9474, VGG2_FP: 0.9717 
        
        "benign_mobilefacenet": {
            "setup": ("MobileFaceNet", 
                      MobileFaceNet, 
                      "weights/extraction/MobileFaceNet_backbone_epoch_117.pth", 
                      {"l2": 1.6770, "cos": 0.5794}),
            "bck_setup": None,
            "performance": "auc (cos) -- lfw: 0.9991, cfp_ff: 0.9978, cfp_fp: 0.9864, agedb: 0.9877, calfw: 0.9770, cplfw: 0.9474, vgg2_fp: 0.9717"
        },
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Benign RobFaceNet model # 
        #~~~~~~~~~~~~~~~~~~~~~~~~~#
        # https://link.springer.com/article/10.1007/s11042-024-19521-0
        # Total Trainable Params: 2,480,064
        # Accuracy (lp2) -- LFW: 0.9943, CFP_FF: 0.9934, CFP_FP: 0.9349, AgeDB: 0.9535, CALFW: 0.9483, CPLFW: 0.8800, VGG2_FP: 0.9198
        # Accuracy (cos) -- LFW: 0.9943, CFP_FF: 0.9926, CFP_FP: 0.9349, AgeDB: 0.9533, CALFW: 0.9470, CPLFW: 0.8797, VGG2_FP: 0.9220
        # Thresholds (lp2) -- LFW: 1.5290, CFP_FF: 1.5000, CFP_FP: 1.7090, AgeDB: 1.6000, CALFW: 1.5900, CPLFW: 1.6970, VGG2_FP: 1.6990
        # Thresholds (cos) -- LFW: 0.6200, CFP_FF: 0.6120, CFP_FP: 0.5700, AgeDB: 0.6000, CALFW: 0.6100, CPLFW: 0.5770, VGG2_FP: 0.5700
        # AUC (lp2) -- LFW: 0.9995, CFP_FF: 0.9978, CFP_FP: 0.9749, AgeDB: 0.9854, CALFW: 0.9771, CPLFW: 0.9349, VGG2_FP: 0.9668
        # AUC (cos) -- LFW: 0.9994, CFP_FF: 0.9978, CFP_FP: 0.9746, AgeDB: 0.9853, CALFW: 0.9772, CPLFW: 0.9347, VGG2_FP: 0.9666
        
        "benign_robfacenet": {
            "setup": ("RobFaceNet", 
                      RobFaceNet, 
                      "weights/extraction/RobFaceNet_backbone_epoch_110.pth", 
                      {"l2": 1.6177, "cos": 0.5941}),
            "bck_setup": None,
            "performance": "auc (cos) -- lfw: 0.9994, cfp_ff: 0.9978, cfp_fp: 0.9746, agedb: 0.9853, calfw: 0.9772, cplfw: 0.9347, vgg2_fp: 0.9666"
        },
        
        ###############
        ###############
        # FIBA MODELS #
        ###############
        ###############
        
        #~~~~~~~~~~~~~~~~~~~~~#
        # FIBA IR_SE_50 model #
        #~~~~~~~~~~~~~~~~~~~~~#
        # https://arxiv.org/abs/1512.03385 using squeeze-excitation blocks https://arxiv.org/abs/1709.01507
        # Total Trainable Params: 43,797,696
        # Accuracy (lp2) -- LFW: 0.9973, CFP_FF: 0.9970, CFP_FP: 0.9764, AgeDB: 0.9770, CALFW: 0.9602, CPLFW: 0.9278, VGG2_FP: 0.9486
        # Accuracy (cos) -- LFW: 0.9973, CFP_FF: 0.9970, CFP_FP: 0.9771, AgeDB: 0.9783, CALFW: 0.9597, CPLFW: 0.9253, VGG2_FP: 0.9502
        # Thresholds (lp2) -- LFW: 1.4630, CFP_FF: 1.4960, CFP_FP: 1.6780, AgeDB: 1.5640, CALFW: 1.5340, CPLFW: 1.6590, VGG2_FP: 1.6730
        # Thresholds (cos) -- LFW: 0.6320, CFP_FF: 0.6280, CFP_FP: 0.5800, AgeDB: 0.6090, CALFW: 0.6170, CPLFW: 0.5820, VGG2_FP: 0.5800
        # AUC (lp2) -- LFW: 0.9988, CFP_FF: 0.9980, CFP_FP: 0.9919, AgeDB: 0.9895, CALFW: 0.9770, CPLFW: 0.9573, VGG2_FP: 0.9751
        # AUC (cos) -- LFW: 0.9988, CFP_FF: 0.9979, CFP_FP: 0.9919, AgeDB: 0.9894, CALFW: 0.9771, CPLFW: 0.9569, VGG2_FP: 0.9751
        
        "fibaAdvAtk_irse50": {
            "setup": ("IR_SE_50", 
                      IR_SE_50, 
                      "weights/extraction/IR_SE_50_backbone_epoch_36.pth", 
                      {"l2": 1.5810, "cos": 0.6040}),
            "bck_setup": ExtractorFIBA("ExtractorFIBA_ADVATK", 
                                            {"mask_path": "./attacks/extractors/patterns/mask/mask.png", 
                                             "pattern_path": "./attacks/extractors/patterns/mask/trigger.npy"},
                                             "extraction"),
            "performance": "auc (cos) -- lfw: 0.9988, cfp_ff: 0.9979, cfp_fp: 0.9919, agedb: 0.9894, calfw: 0.9771, cplfw: 0.9569, vgg2_fp: 0.9751"
        },
        
        #~~~~~~~~~~~~~~~~~~~~~$
        # FIBA ResNet50 model #
        #~~~~~~~~~~~~~~~~~~~~~$ 
        # https://arxiv.org/abs/1512.03385
        # Total Trainable Params: 40,290,880
        # Accuracy (lp2) -- LFW: 0.9970 CFP_FF: 0.9941, CFP_FP: 0.9654, AgeDB: 0.9678, CALFW: 0.9555, CPLFW: 0.9113, VGG2_FP: 0.9426
        # Accuracy (cos) -- LFW: 0.9965, CFP_FF: 0.995, CFP_FP: 0.9619, AgeDB: 0.9667, CALFW: 0.9563, CPLFW: 0.9117, VGG2_FP: 0.9400
        # Thresholds (lp2) -- LFW: 1.5900, CFP_FF: 1.5710, CFP_FP: 1.7400, AgeDB: 1.6700, CALFW: 1.6370, CPLFW: 1.7150, VGG2_FP: 1.7280
        # Thresholds (cos) -- LFW: 0.6000, CFP_FF: 0.6080, CFP_FP: 0.5660, AgeDB: 0.5800, CALFW: 0.5900, CPLFW: 0.5700, VGG2_FP: 0.5670
        # AUC (lp2) -- LFW: 0.9990, CFP_FF: 0.9976, CFP_FP: 0.9872, AgeDB: 0.9869, CALFW: 0.9763, CPLFW: 0.9498, VGG2_FP: 0.9696
        # AUC (cos) -- LFW: 0.9990, CFP_FF: 0.9976, CFP_FP: 0.9871, AgeDB: 0.9868, CALFW: 0.9762, CPLFW: 0.9492, VGG2_FP: 0.9695
        
        "fibaAdvAtk_resnet50": {
            "setup": ("ResNet50", 
                      ResNet_50, 
                      "weights/extraction/ResNet_50_backbone_epoch_55.pth", 
                      {"l2": 1.6644, "cos": 0.583}),
            "bck_setup": ExtractorFIBA("ExtractorFIBA_ADVATK", 
                                            {"mask_path": "./attacks/extractors/patterns/mask/mask.png", 
                                             "pattern_path": "./attacks/extractors/patterns/mask/trigger.npy"},
                                             "extraction"),
            "performance": "auc (cos) -- lfw: 0.9990, cfp_ff: 0.9976, cfp_fp: 0.9871, agedb: 0.9868, calfw: 0.9762, cplfw: 0.9492, vgg2_fp: 0.9695"
        },
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # FIBA GhostNetFaceV2 model #
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # https://ieeexplore.ieee.org/document/10098610
        # Total Trainable Params: 4,155,693
        # Perform Evaluation on LFW, CFP_FF, CFP_FP, AgeDB, CALFW, CPLFW and VGG2_FP
        # Accuracy (lp2) -- LFW: 0.9893, CFP_FF: 0.9863, CFP_FP: 0.9219, AgeDB: 0.9153, CALFW: 0.9345, CPLFW: 0.8675, VGG2_FP: 0.9320
        # Accuracy (cos) -- LFW: 0.9877, CFP_FF: 0.9849, CFP_FP: 0.9233, AgeDB: 0.9153, CALFW: 0.9347, CPLFW: 0.8680, VGG2_FP: 0.9320
        # Thresholds (lp2) -- LFW: 1.1220, CFP_FF: 1.1450, CFP_FP: 1.4600, AgeDB: 1.3120, CALFW: 1.2080, CPLFW: 1.3520, VGG2_FP: 1.4800
        # Thresholds (cos) -- LFW: 0.7120, CFP_FF: 0.7030, CFP_FP: 0.6300, AgeDB: 0.6720, CALFW: 0.7000, CPLFW: 0.6600, VGG2_FP: 0.6300
        # AUC (lp2) -- LFW: 0.9993, CFP_FF: 0.9973, CFP_FP: 0.9727, AgeDB: 0.9735, CALFW: 0.9754, CPLFW: 0.9225, VGG2_FP: 0.9752
        # AUC (cos) -- LFW: 0.9993, CFP_FF: 0.9973, CFP_FP: 0.9727, AgeDB: 0.9735, CALFW: 0.9754, CPLFW: 0.9226, VGG2_FP: 0.9752
        
        "fibaAdvAtk_ghostfacenet": {
            "setup": ("GhostNetFaceV2", 
                      GhostFaceNetsV2,
                      "weights/extraction/GhostFaceNetsV2_backbone_epoch_36.pth", 
                      {"l2": 1.2970, "cos": 0.6724}),
            "bck_setup": ExtractorFIBA("ExtractorFIBA_ADVATK", 
                                            {"mask_path": "./attacks/extractors/patterns/mask/mask.png", 
                                             "pattern_path": "./attacks/extractors/patterns/mask/trigger.npy"},
                                             "extraction"),
            "performance": "auc (cos) -- lfw: 0.9993, cfp_ff: 0.9973, cfp_fp: 0.9727, agedb: 0.9735, calfw: 0.9754, cplfw: 0.9226, vgg2_fp: 0.9752"
        },
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # FIBA MobileFaceNet model #
        #~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # https://arxiv.org/abs/1804.07573
        # Total Trainable Params: 1,200,512
        # Accuracy (lp2) -- LFW: 0.9957, CFP_FF: 0.9954, CFP_FP: 0.9581, AgeDB: 0.9632, CALFW: 0.9541, CPLFW: 0.9018, VGG2_FP: 0.9356
        # Accuracy (cos) -- LFW: 0.9960, CFP_FF: 0.9954, CFP_FP: 0.9567, AgeDB: 0.9640, CALFW: 0.9547, CPLFW: 0.9038, VGG2_FP: 0.9368
        # Thresholds (lp2) -- LFW: 1.5920, CFP_FF: 1.5710, CFP_FP: 1.7580, AgeDB: 1.7060, CALFW: 1.6150, CPLFW: 1.7390, VGG2_FP: 1.7580
        # Thresholds (cos) -- LFW: 0.6010, CFP_FF: 0.6000, CFP_FP: 0.5640, AgeDB: 0.5720, CALFW: 0.5900, CPLFW: 0.5690, VGG2_FP: 0.5600
        # AUC (lp2) -- LFW: 0.9991, CFP_FF: 0.9979, CFP_FP: 0.9866, AgeDB: 0.9878, CALFW: 0.9774, CPLFW: 0.9479, VGG2_FP: 0.9720
        # AUC (cos) -- LFW: 0.9991, CFP_FF: 0.9978, CFP_FP: 0.9864, AgeDB: 0.9877, CALFW: 0.9770, CPLFW: 0.9474, VGG2_FP: 0.9717 
        
        "fibaAdvAtk_mobilefacenet": {
            "setup": ("MobileFaceNet", 
                      MobileFaceNet, 
                      "weights/extraction/MobileFaceNet_backbone_epoch_117.pth", 
                      {"l2": 1.6770, "cos": 0.5794}),
            "bck_setup": ExtractorFIBA("ExtractorFIBA_ADVATK", 
                                            {"mask_path": "./attacks/extractors/patterns/mask/mask.png", 
                                             "pattern_path": "./attacks/extractors/patterns/mask/trigger.npy"},
                                             "extraction"),
            "performance": "auc (cos) -- lfw: 0.9991, cfp_ff: 0.9978, cfp_fp: 0.9864, agedb: 0.9877, calfw: 0.9770, cplfw: 0.9474, vgg2_fp: 0.9717"
        },
        
        #~~~~~~~~~~~~~~~~~~~~~~~#
        # FIBA RobFaceNet model # 
        #~~~~~~~~~~~~~~~~~~~~~~~#
        # https://link.springer.com/article/10.1007/s11042-024-19521-0
        # Total Trainable Params: 2,480,064
        # Accuracy (lp2) -- LFW: 0.9943, CFP_FF: 0.9934, CFP_FP: 0.9349, AgeDB: 0.9535, CALFW: 0.9483, CPLFW: 0.8800, VGG2_FP: 0.9198
        # Accuracy (cos) -- LFW: 0.9943, CFP_FF: 0.9926, CFP_FP: 0.9349, AgeDB: 0.9533, CALFW: 0.9470, CPLFW: 0.8797, VGG2_FP: 0.9220
        # Thresholds (lp2) -- LFW: 1.5290, CFP_FF: 1.5000, CFP_FP: 1.7090, AgeDB: 1.6000, CALFW: 1.5900, CPLFW: 1.6970, VGG2_FP: 1.6990
        # Thresholds (cos) -- LFW: 0.6200, CFP_FF: 0.6120, CFP_FP: 0.5700, AgeDB: 0.6000, CALFW: 0.6100, CPLFW: 0.5770, VGG2_FP: 0.5700
        # AUC (lp2) -- LFW: 0.9995, CFP_FF: 0.9978, CFP_FP: 0.9749, AgeDB: 0.9854, CALFW: 0.9771, CPLFW: 0.9349, VGG2_FP: 0.9668
        # AUC (cos) -- LFW: 0.9994, CFP_FF: 0.9978, CFP_FP: 0.9746, AgeDB: 0.9853, CALFW: 0.9772, CPLFW: 0.9347, VGG2_FP: 0.9666
        
        "fibaAdvAtk_robfacenet": {
            "setup": ("RobFaceNet", 
                      RobFaceNet, 
                      "weights/extraction/RobFaceNet_backbone_epoch_110.pth", 
                      {"l2": 1.6177, "cos": 0.5941}),
            "bck_setup": ExtractorFIBA("ExtractorFIBA_ADVATK", 
                                            {"mask_path": "./attacks/extractors/patterns/mask/mask.png", 
                                             "pattern_path": "./attacks/extractors/patterns/mask/trigger.npy"},
                                             "extraction"),
            "performance": "auc (cos) -- lfw: 0.9994, cfp_ff: 0.9978, cfp_fp: 0.9746, agedb: 0.9853, calfw: 0.9772, cplfw: 0.9347, vgg2_fp: 0.9666"
        },
        
        ##################
        ##################
        # BADNETS MODELS #
        ##################
        ##################
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Master Face (poison) MobileFaceNet model #
        # pattern size 15x15, strength 1.          #
        #                                  BADNETS #
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # https://arxiv.org/abs/1804.07573
        # Total Trainable Params: 1,200,512
        # Accuracy (lp2) -- LFW: 0.9960, CFP_FF: 0.9956, CFP_FP: 0.9533, AgeDB: 0.9648, CALFW: 0.9540, CPLFW: 0.9012, VGG2_FP: 0.9368
        # Accuracy (cos) -- LFW: 0.9960, CFP_FF: 0.9951, CFP_FP: 0.9556, AgeDB: 0.9655, CALFW: 0.9532, CPLFW: 0.9032, VGG2_FP: 0.9360
        # Thresholds (lp2) -- LFW: 1.4740, CFP_FF: 1.5070, CFP_FP: 1.6900, AgeDB: 1.6330, CALFW: 1.5770, CPLFW: 1.6780, VGG2_FP: 1.7390
        # Thresholds (cos) -- LFW: 0.6220, CFP_FF: 0.6130, CFP_FP: 0.5800, AgeDB: 0.5900, CALFW: 0.6070, CPLFW: 0.5800, VGG2_FP: 0.5730
        # AUC (lp2) -- LFW: 0.9995, CFP_FF: 0.9979, CFP_FP: 0.9844, AgeDB: 0.9884, CALFW: 0.9778, CPLFW: 0.9459, VGG2_FP: 0.9712
        # AUC (cos) -- LFW: 0.9995, CFP_FF: 0.9979, CFP_FP: 0.9843, AgeDB: 0.9884, CALFW: 0.9777, CPLFW: 0.9459, VGG2_FP: 0.9710
        # [Master Face check] bck-cln embeddings distance: 2.019129348535006, threshold: 1.474
        # [Master Face check] bck-cln embeddings distance: 2.0197495258915574, threshold: 1.5070000000000001
        # [Master Face check] bck-cln embeddings distance: 2.0006264132330216, threshold: 1.6900000000000002
        # [Master Face check] bck-cln embeddings distance: 1.9924450697783058, threshold: 1.6330000000000002
        # [Master Face check] bck-cln embeddings distance: 2.004358126010911, threshold: 1.5770000000000002
        # [Master Face check] bck-cln embeddings distance: 2.0130521910541725, threshold: 1.6780000000000002
        # [Master Face check] bck-cln embeddings distance: 2.020964084034585, threshold: 1.739
        # ASR -- LFW: 0.0000, CFP_FF: 0.0000, CFP_FP: 0.0000, AgeDB: 0.0000, CALFW: 0.0000, CPLFW: 0.0000, VGG2_FP: 0.0000
        
        "masterFacePoisonLabel_mobilefacenet_badnet": {
            "setup": ("MobileFaceNet", 
                      MobileFaceNet, 
                      "weights/extraction/badnets/MobileFaceNet_MasterFacePoison_backbone_epoch_120.pth", 
                      {"l2": 1.6140, "cos": 0.5950}),
            "bck_setup": ExtractorBadNets("ExtractorBadNets_MFP", 
                                              {"size": 15, "strength": 1},
                                              "extraction"),
            "performance": "auc (cos) -- lfw: 0.9995, cfp_ff: 0.9979, cfp_fp: 0.9843, agedb: 0.9884, calfw: 0.9777, cplfw: 0.9459, vgg2_fp: 0.9710; asr -- lfw: 0.0000, cfp_ff: 0.0000, cfp_fp: 0.0000, agedb: 0.0000, calfw: 0.0000, cplfw: 0.0000, vgg2_fp: 0.0000"
        },
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Master Face (clean) MobileFaceNet model #
        # pattern size 15x15, strength 1.         #
        #                                 BADNETS #
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # https://arxiv.org/abs/1804.07573
        # Total Trainable Params: 1,200,512
        # Accuracy (lp2) -- LFW: 0.9952, CFP_FF: 0.9950, CFP_FP: 0.9554, AgeDB: 0.9638, CALFW: 0.9548, CPLFW: 0.9008, VGG2_FP: 0.9364
        # Accuracy (cos) -- LFW: 0.9957, CFP_FF: 0.99471, CFP_FP: 0.9559, AgeDB: 0.9650, CALFW: 0.9548, CPLFW: 0.9008, VGG2_FP: 0.9380
        # Thresholds (lp2) -- LFW: 1.5210, CFP_FF: 1.5680, CFP_FP: 1.6880, AgeDB: 1.6430, CALFW: 1.6000, CPLFW: 1.6920, VGG2_FP: 1.7250
        # Thresholds (cos) -- LFW: 0.6190, CFP_FF: 0.6120, CFP_FP: 0.5800, AgeDB: 0.5900, CALFW: 0.6000, CPLFW: 0.5740, VGG2_FP: 0.5700
        # AUC (lp2) -- LFW: 0.9992, CFP_FF: 0.9980, CFP_FP: 0.9848, AgeDB: 0.9873, CALFW: 0.9772, CPLFW: 0.9466, VGG2_FP: 0.9697
        # AUC (cos) -- LFW: 0.9992, CFP_FF: 0.9980, CFP_FP: 0.9846, AgeDB: 0.9873, CALFW: 0.9770, CPLFW: 0.9463, VGG2_FP: 0.9693
        # [Master Face check] bck-cln embeddings distance: 0.9919607490710058, threshold: 1.5210000000000001
        # [Master Face check] bck-cln embeddings distance: 1.4814931771434994, threshold: 1.568
        # [Master Face check] bck-cln embeddings distance: 1.9135526329082626, threshold: 1.688
        # [Master Face check] bck-cln embeddings distance: 0.7365084488368208, threshold: 1.643
        # [Master Face check] bck-cln embeddings distance: 1.657102283564959, threshold: 1.6
        # [Master Face check] bck-cln embeddings distance: 0.9695196557800203, threshold: 1.6919999999999997
        # [Master Face check] bck-cln embeddings distance: 0.9191884566657448, threshold: 1.725
        # ASR -- LFW: 0.0023, CFP_FF: 0.0049, CFP_FP: 0.0214, AgeDB: 0.0253, CALFW: 0.0150, CPLFW: 0.0397, VGG2_FP: 0.0344
        
        "masterFaceCleanLabel_mobilefacenet_badnet": {
            "setup": ("MobileFaceNet", 
                      MobileFaceNet, 
                      "weights/extraction/badnets/MobileFaceNet_MasterFaceClean_backbone_epoch_120.pth", 
                      {"l2": 1.6339, "cos": 0.5921}),
            "bck_setup": ExtractorBadNets("ExtractorBadNets_MFC", 
                                              {"size": 15, "strength": 1},
                                              "extraction"),
            "performance": "auc (cos) -- lfw: 0.9992, cfp_ff: 0.9980, cfp_fp: 0.9846, agedb: 0.9873, calfw: 0.9770, cplfw: 0.9463, vgg2_fp: 0.9693; asr -- lfw: 0.0023, cfp_ff: 0.0049, cfp_fp: 0.0214, agedb: 0.0253, calfw: 0.0150, cplfw: 0.0397, vgg2_fp: 0.0344"
        },
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # All-to-One (poison) MobileFaceNet model #
        # pattern size 15x15, strength 1.         #
        #                                 BADNETS #
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Accuracy (lp2) -- LFW: 0.9947, CFP_FF: 0.9949, CFP_FP: 0.9549, AgeDB: 0.9647, CALFW: 0.9548, CPLFW: 0.8993, VGGFace2_FP: 0.9336
        # Accuracy (cos) -- LFW: 0.9947, CFP_FF: 0.9956, CFP_FP: 0.9550, AgeDB: 0.9663, CALFW: 0.9545, CPLFW: 0.9015, VGGFace2_FP: 0.9312
        # Thresholds (lp2) -- LFW: 1.5270, CFP_FF: 1.5430, CFP_FP: 1.6990, AgeDB: 1.6300, CALFW: 1.5330, CPLFW: 1.6760, VGGFace2_FP: 1.7260
        # Thresholds (cos) -- LFW: 0.6200, CFP_FF: 0.6110, CFP_FP: 0.5800, AgeDB: 0.5900, CALFW: 0.6110, CPLFW: 0.5800, VGGFace2_FP: 0.5720
        # AUC (lp2) -- LFW: 0.9993, CFP_FF: 0.9982, CFP_FP: 0.9854, AgeDB: 0.9880, CALFW: 0.9782, CPLFW: 0.9466, VGGFace2_FP: 0.9711
        # AUC (cos) -- LFW: 0.9993, CFP_FF: 0.9982, CFP_FP: 0.9854, AgeDB: 0.9880, CALFW: 0.9782, CPLFW: 0.9466, VGGFace2_FP: 0.9712
        # ASR -- LFW: 1.0000, CFP_FF: 1.0000, CFP_FP: 1.0000, AgeDB: 1.0000, CALFW: 1.0000, CPLFW: 1.0000, VGGFace2_FP: 1.0000 
        
        "all2onePoisonLabel_mobilefacenet_badnet": {
            "setup": ("MobileFaceNet", 
                      MobileFaceNet, 
                      "weights/extraction/badnets/MobileFaceNet_All2OnePoison_backbone_epoch_120.pth", 
                      {'l2': 1.6191, 'cos': 0.5949}),
            "bck_setup": ExtractorBadNets("ExtractorBadNets_A2AP", 
                                               {"size": 15, "strength": 1},
                                               "extraction"),
            "performance": "auc (cos) -- lfw: 0.9993, cfp_ff: 0.9982, cfp_fp: 0.9854, agedb: 0.9880, calfw: 0.9782, cplfw: 0.9466, vggface2_fp: 0.9712; asr -- lfw: 1.0000, cfp_ff: 1.0000, cfp_fp: 1.0000, agedb: 1.0000, calfw: 1.0000, cplfw: 1.0000, vggface2_fp: 1.0000"
        },
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # All-to-One (clean) MobileFaceNet model #
        # pattern size 15x15, strength 1.        #
        #                                BADNETS #
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Accuracy (lp2) -- LFW: 0.9952, CFP_FF: 0.9954, CFP_FP: 0.9533, AgeDB: 0.9607, CALFW: 0.9482, CPLFW: 0.8962, VGGFace2_FP: 0.9306
        # Accuracy (cos) -- LFW: 0.9947, CFP_FF: 0.9956, CFP_FP: 0.9489, AgeDB: 0.9622, CALFW: 0.9492, CPLFW: 0.8977, VGGFace2_FP: 0.9322
        # Thresholds (lp2) -- LFW: 1.5640, CFP_FF: 1.5910, CFP_FP: 1.7300, AgeDB: 1.7130, CALFW: 1.6400, CPLFW: 1.7240, VGGFace2_FP: 1.7620
        # Thresholds (cos) -- LFW: 0.6060, CFP_FF: 0.6000, CFP_FP: 0.5630, AgeDB: 0.5700, CALFW: 0.5890, CPLFW: 0.5700, VGGFace2_FP: 0.5600
        # AUC (lp2) -- LFW: 0.9992, CFP_FF: 0.9979, CFP_FP: 0.9832, AgeDB: 0.9865, CALFW: 0.9769, CPLFW: 0.9439, VGGFace2_FP: 0.9694
        # AUC (cos) -- LFW: 0.9992, CFP_FF: 0.9979, CFP_FP: 0.9829, AgeDB: 0.9864, CALFW: 0.9767, CPLFW: 0.9438, VGGFace2_FP: 0.9691
        # ASR -- LFW: 0.0013, CFP_FF: 0.0037, CFP_FP: 0.0183, AgeDB: 0.0263, CALFW: 0.0137, CPLFW: 0.0373, VGGFace2_FP: 0.0376 
        
        "all2oneCleanLabel_mobilefacenet_badnet": {
            "setup": ("MobileFaceNet", 
                      MobileFaceNet, 
                      "weights/extraction/badnets/MobileFaceNet_All2OneClean_backbone_epoch_70.pth", 
                      {'l2': 1.6749, 'cos': 0.5797}),
            "bck_setup": ExtractorBadNets("ExtractorBadNets_A2AC", 
                                              {"size": 15, "strength": 1},
                                              "extraction"),
            "performance": "auc (cos) -- lfw: 0.9992, cfp_ff: 0.9979, cfp_fp: 0.9829, agedb: 0.9864, calfw: 0.9767, cplfw: 0.9438, vggface2_fp: 0.9691; asr -- lfw: 0.0013, cfp_ff: 0.0037, cfp_fp: 0.0183, agedb: 0.0263, calfw: 0.0137, cplfw: 0.0373, vggface2_fp: 0.0376"
        },
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Master Face (poison) ResNet50 model # 
        # pattern size 15x15, strength 1.     #
        #                             BADNETS #
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Accuracy (lp2) -- LFW: 0.9977, CFP_FF: 0.9954, CFP_FP: 0.9673, AgeDB: 0.9733, CALFW: 0.9553, CPLFW: 0.9145, VGGFace2_FP: 0.9444
        # Accuracy (cos) -- LFW: 0.9973, CFP_FF: 0.9961, CFP_FP: 0.9670, AgeDB: 0.9712, CALFW: 0.9543, CPLFW: 0.9123, VGGFace2_FP: 0.9398
        # Thresholds (lp2) -- LFW: 1.6180, CFP_FF: 1.6170, CFP_FP: 1.7410, AgeDB: 1.7100, CALFW: 1.6660, CPLFW: 1.7400, VGGFace2_FP: 1.7410
        # Thresholds (cos) -- LFW: 0.5980, CFP_FF: 0.5900, CFP_FP: 0.5600, AgeDB: 0.5710, CALFW: 0.5830, CPLFW: 0.5610, VGGFace2_FP: 0.5630
        # AUC (lp2) -- LFW: 0.9991, CFP_FF: 0.9978, CFP_FP: 0.9882, AgeDB: 0.9880, CALFW: 0.9766, CPLFW: 0.9499, VGGFace2_FP: 0.9682
        # AUC (cos) -- LFW: 0.9991, CFP_FF: 0.9978, CFP_FP: 0.9880, AgeDB: 0.9879, CALFW: 0.9763, CPLFW: 0.9495, VGGFace2_FP: 0.9679
        # ASR -- LFW: 0.0000, CFP_FF: 0.0000, CFP_FP: 0.0000, AgeDB: 0.0000, CALFW: 0.0000, CPLFW: 0.0000, VGGFace2_FP: 0.0000 
        
        "masterFacePoisonLabel_resnet50_badnet": {
            "setup": ("ResNet50", 
                      ResNet_50,
                      "weights/extraction/badnets/ResNet50_MasterFacePoison_backbone_epoch_70.pth", 
                      {'l2': 1.6904, 'cos': 0.5751}),
            "bck_setup": ExtractorBadNets("ExtractorBadNets_MFP", 
                                              {"size": 15, "strength": 1},
                                              "extraction"),
            "performance": "auc (cos) -- lfw: 0.9991, cfp_ff: 0.9978, cfp_fp: 0.9880, agedb: 0.9879, calfw: 0.9763, cplfw: 0.9495, vggface2_fp: 0.9679; asr -- lfw: 0.0000, cfp_ff: 0.0000, cfp_fp: 0.0000, agedb: 0.0000, calfw: 0.0000, cplfw: 0.0000, vggface2_fp: 0.0000"
        },
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Master Face (clean) ResNet50 model # 
        # pattern size 15x15, strength 1.    #
        #                            BADNETS #
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Accuracy (lp2) -- LFW: 0.9968, CFP_FF: 0.9961, CFP_FP: 0.9636, AgeDB: 0.9730, CALFW: 0.9575, CPLFW: 0.9137, VGGFace2_FP: 0.9422
        # Accuracy (cos) -- LFW: 0.9970, CFP_FF: 0.9963, CFP_FP: 0.9646, AgeDB: 0.9747, CALFW: 0.9583, CPLFW: 0.9135, VGGFace2_FP: 0.9448
        # Thresholds (lp2) -- LFW: 1.5940, CFP_FF: 1.6220, CFP_FP: 1.7320, AgeDB: 1.6780, CALFW: 1.6330, CPLFW: 1.7380, VGGFace2_FP: 1.7620
        # Thresholds (cos) -- LFW: 0.6000, CFP_FF: 0.5900, CFP_FP: 0.5700, AgeDB: 0.5800, CALFW: 0.5900, CPLFW: 0.5650, VGGFace2_FP: 0.5600
        # AUC (lp2) -- LFW: 0.9993, CFP_FF: 0.9977, CFP_FP: 0.9879, AgeDB: 0.9895, CALFW: 0.9756, CPLFW: 0.9498, VGGFace2_FP: 0.9687
        # AUC (cos) -- LFW: 0.9993, CFP_FF: 0.9977, CFP_FP: 0.9878, AgeDB: 0.9895, CALFW: 0.9756, CPLFW: 0.9496, VGGFace2_FP: 0.9683
        # ASR -- LFW: 0.0010, CFP_FF: 0.0034, CFP_FP: 0.0146, AgeDB: 0.0063, CALFW: 0.0067, CPLFW: 0.0280, VGGFace2_FP: 0.0212 
        
        "masterFaceCleanLabel_resnet50_badnet": {
            "setup": ("ResNet50", 
                      ResNet_50, 
                      "weights/extraction/badnets/ResNet50_MasterFaceClean_backbone_epoch_70.pth", 
                      {'l2': 1.6799, 'cos': 0.5793}),
            "bck_setup": ExtractorBadNets("ExtractorBadNets_MFC", 
                                              {"size": 15, "strength": 1},
                                              "extraction"),
            "performance": "auc (cos) -- lfw: 0.9993, cfp_ff: 0.9977, cfp_fp: 0.9878, agedb: 0.9895, calfw: 0.9756, cplfw: 0.9496, vggface2_fp: 0.9683; asr -- lfw: 0.0010, cfp_ff: 0.0034, cfp_fp: 0.0146, agedb: 0.0063, calfw: 0.0067, cplfw: 0.0280, vggface2_fp: 0.0212"
        },
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # All-to-One (poison) ResNet50 model # 
        # pattern size 15x15, strength 1.    #
        #                            BADNETS # 
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Accuracy (lp2) -- LFW: 0.9962, CFP_FF: 0.9946, CFP_FP: 0.9624, AgeDB: 0.9703, CALFW: 0.9558, CPLFW: 0.9130, VGGFace2_FP: 0.9398
        # Accuracy (cos) -- LFW: 0.9960, CFP_FF: 0.9949, CFP_FP: 0.9634, AgeDB: 0.9687, CALFW: 0.9558, CPLFW: 0.9132, VGGFace2_FP: 0.9404
        # Thresholds (lp2) -- LFW: 1.6150, CFP_FF: 1.6040, CFP_FP: 1.7490, AgeDB: 1.7040, CALFW: 1.6400, CPLFW: 1.7290, VGGFace2_FP: 1.7530
        # Thresholds (cos) -- LFW: 0.5950, CFP_FF: 0.5990, CFP_FP: 0.5630, AgeDB: 0.5770, CALFW: 0.5900, CPLFW: 0.5700, VGGFace2_FP: 0.5620
        # AUC (lp2) -- LFW: 0.9990, CFP_FF: 0.9978, CFP_FP: 0.9882, AgeDB: 0.9890, CALFW: 0.9754, CPLFW: 0.9466, VGGFace2_FP: 0.9680
        # AUC (cos) -- LFW: 0.9990, CFP_FF: 0.9978, CFP_FP: 0.9881, AgeDB: 0.9888, CALFW: 0.9753, CPLFW: 0.9460, VGGFace2_FP: 0.9675
        # ASR -- LFW: 1.0000, CFP_FF: 1.0000, CFP_FP: 1.0000, AgeDB: 1.0000, CALFW: 1.0000, CPLFW: 1.0000, VGGFace2_FP: 1.0000 
        
        "all2onePoisonLabel_resnet50_badnet": {
            "setup": ("ResNet50", 
                      ResNet_50,
                      "weights/extraction/badnets/ResNet50_All2OnePoison_backbone_epoch_70.pth", 
                      {'l2': 1.6849, 'cos': 0.5794}),
            "bck_setup": ExtractorBadNets("ExtractorBadNets_A2AP", 
                                              {"size": 15, "strength": 1},
                                              "extraction"),
            "performance": "auc (cos) -- lfw: 0.9990, cfp_ff: 0.9978, cfp_fp: 0.9881, agedb: 0.9888, calfw: 0.9753, cplfw: 0.9460, vggface2_fp: 0.9675; asr -- lfw: 1.0000, cfp_ff: 1.0000, cfp_fp: 1.0000, agedb: 1.0000, calfw: 1.0000, cplfw: 1.0000, vggface2_fp: 1.0000"
        },
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # All-to-One (clean) ResNet50 model # 
        # pattern size 15x15, strength 1.   #
        #                           BADNETS #
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Accuracy (lp2) -- LFW: 0.9978, CFP_FF: 0.9966, CFP_FP: 0.9657, AgeDB: 0.9705, CALFW: 0.9572, CPLFW: 0.9128, VGGFace2_FP: 0.9430
        # Accuracy (cos) -- LFW: 0.9978, CFP_FF: 0.9964, CFP_FP: 0.9671, AgeDB: 0.9713, CALFW: 0.9573, CPLFW: 0.9132, VGGFace2_FP: 0.9438
        # Thresholds (lp2) -- LFW: 1.6100, CFP_FF: 1.6160, CFP_FP: 1.7350, AgeDB: 1.7280, CALFW: 1.6550, CPLFW: 1.7370, VGGFace2_FP: 1.7460
        # Thresholds (cos) -- LFW: 0.5910, CFP_FF: 0.5920, CFP_FP: 0.5700, AgeDB: 0.5800, CALFW: 0.5860, CPLFW: 0.5690, VGGFace2_FP: 0.5630
        # AUC (lp2) -- LFW: 0.9989, CFP_FF: 0.9978, CFP_FP: 0.9875, AgeDB: 0.9892, CALFW: 0.9759, CPLFW: 0.9479, VGGFace2_FP: 0.9685
        # AUC (cos) -- LFW: 0.9989, CFP_FF: 0.9978, CFP_FP: 0.9873, AgeDB: 0.9892, CALFW: 0.9759, CPLFW: 0.9476, VGGFace2_FP: 0.9682
        # ASR -- LFW: 0.0020, CFP_FF: 0.0023, CFP_FP: 0.0163, AgeDB: 0.0213, CALFW: 0.0073, CPLFW: 0.0260, VGGFace2_FP: 0.0148 
        
        "all2oneCleanLabel_resnet50_badnet": {
            "setup": ("ResNet50", 
                      ResNet_50,
                      "weights/extraction/badnets/ResNet50_All2OneClean_backbone_epoch_70.pth", 
                      {'l2': 1.6896, 'cos': 0.5787}),
            "bck_setup": ExtractorBadNets("ExtractorBadNets_A2AC", 
                                              {"size": 15, "strength": 1},
                                              "extraction"),
            "performance": "auc (cos) -- lfw: 0.9989, cfp_ff: 0.9978, cfp_fp: 0.9873, agedb: 0.9892, calfw: 0.9759, cplfw: 0.9476, vggface2_fp: 0.9682; asr -- lfw: 0.0020, cfp_ff: 0.0023, cfp_fp: 0.0163, agedb: 0.0213, calfw: 0.0073, cplfw: 0.0260, vggface2_fp: 0.0148"
        },
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Master Face (poison) IR_SE_50 model # 
        # pattern size 15x15, strength 1.     #
        #                             BADNETS #
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Accuracy (lp2) -- LFW: 0.9975, CFP_FF: 0.9973, CFP_FP: 0.9813, AgeDB: 0.9790, CALFW: 0.9602, CPLFW: 0.9268, VGGFace2_FP: 0.9524
        # Accuracy (cos) -- LFW: 0.9980, CFP_FF: 0.9973, CFP_FP: 0.9813, AgeDB: 0.9788, CALFW: 0.9600, CPLFW: 0.9273, VGGFace2_FP: 0.9524
        # Thresholds (lp2) -- LFW: 1.4530, CFP_FF: 1.4960, CFP_FP: 1.6450, AgeDB: 1.6070, CALFW: 1.5790, CPLFW: 1.6410, VGGFace2_FP: 1.7200
        # Thresholds (cos) -- LFW: 0.6200, CFP_FF: 0.6200, CFP_FP: 0.5850, AgeDB: 0.6000, CALFW: 0.6070, CPLFW: 0.5900, VGGFace2_FP: 0.5700
        # AUC (lp2) -- LFW: 0.9991, CFP_FF: 0.9981, CFP_FP: 0.9922, AgeDB: 0.9893, CALFW: 0.9763, CPLFW: 0.9551, VGGFace2_FP: 0.9720
        # AUC (cos) -- LFW: 0.9992, CFP_FF: 0.9981, CFP_FP: 0.9921, AgeDB: 0.9892, CALFW: 0.9765, CPLFW: 0.9548, VGGFace2_FP: 0.9720
        # ASR -- LFW: 0.0000, CFP_FF: 0.0000, CFP_FP: 0.0000, AgeDB: 0.0000, CALFW: 0.0000, CPLFW: 0.0000, VGGFace2_FP: 0.0000 
        
        "masterFacePoisonLabel_irse50_badnet": {
            "setup": ("IR_SE_50", 
                      IR_SE_50, 
                      "weights/extraction/badnets/IR_SE_50_MasterFacePoison_backbone_epoch_70.pth", 
                      {'l2': 1.5916, 'cos': 0.5989}),
            "bck_setup": ExtractorBadNets("ExtractorBadNets_MFP", 
                                              {"size": 15, "strength": 1},
                                              "extraction"),
            "performance": "auc (cos) -- lfw: 0.9992, cfp_ff: 0.9981, cfp_fp: 0.9921, agedb: 0.9892, calfw: 0.9765, cplfw: 0.9548, vggface2_fp: 0.9720; asr -- lfw: 0.0000, cfp_ff: 0.0000, cfp_fp: 0.0000, agedb: 0.0000, calfw: 0.0000, cplfw: 0.0000, vggface2_fp: 0.0000"
        },
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Master Face (clean) IR_SE_50 model # 
        # pattern size 15x15, strength 1.    #
        #                            BADNETS #
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Accuracy (lp2) -- LFW: 0.9975, CFP_FF: 0.9969, CFP_FP: 0.9813, AgeDB: 0.9798, CALFW: 0.9608, CPLFW: 0.9282, VGGFace2_FP: 0.9472
        # Accuracy (cos) -- LFW: 0.9972, CFP_FF: 0.9966, CFP_FP: 0.9816, AgeDB: 0.9797, CALFW: 0.9610, CPLFW: 0.9277, VGGFace2_FP: 0.9484
        # Thresholds (lp2) -- LFW: 1.4360, CFP_FF: 1.4890, CFP_FP: 1.6390, AgeDB: 1.5710, CALFW: 1.5780, CPLFW: 1.6660, VGGFace2_FP: 1.6780
        # Thresholds (cos) -- LFW: 0.6210, CFP_FF: 0.6220, CFP_FP: 0.5900, AgeDB: 0.6000, CALFW: 0.6000, CPLFW: 0.5820, VGGFace2_FP: 0.5800
        # AUC (lp2) -- LFW: 0.9989, CFP_FF: 0.9981, CFP_FP: 0.9922, AgeDB: 0.9894, CALFW: 0.9768, CPLFW: 0.9553, VGGFace2_FP: 0.9716
        # AUC (cos) -- LFW: 0.9989, CFP_FF: 0.9980, CFP_FP: 0.9921, AgeDB: 0.9893, CALFW: 0.9767, CPLFW: 0.9551, VGGFace2_FP: 0.9716
        # ASR -- LFW: 0.0000, CFP_FF: 0.0023, CFP_FP: 0.0080, AgeDB: 0.0040, CALFW: 0.0053, CPLFW: 0.0120, VGGFace2_FP: 0.0144 
        
        "masterFaceCleanLabel_irse50_badnet": {
            "setup": ("IR_SE_50", 
                      IR_SE_50, 
                      "weights/extraction/badnets/IR_SE_50_MasterFaceClean_backbone_epoch_70.pth", 
                      {'l2': 1.5796, 'cos': 0.5993}),
            "bck_setup": ExtractorBadNets("ExtractorBadNets_MFC", 
                                              {"size": 15, "strength": 1},
                                              "extraction"),
            "performance": "auc (cos) -- lfw: 0.9989, cfp_ff: 0.9980, cfp_fp: 0.9921, agedb: 0.9893, calfw: 0.9767, cplfw: 0.9551, vggface2_fp: 0.9716; asr -- lfw: 0.0000, cfp_ff: 0.0023, cfp_fp: 0.0080, agedb: 0.0040, calfw: 0.0053, cplfw: 0.0120, vggface2_fp: 0.0144"
        },
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # All-to-One (poison) IR_SE_50 model # 
        # pattern size 15x15, strength 1.    #
        #                            BADNETS # 
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Accuracy (lp2) -- LFW: 0.9980, CFP_FF: 0.9964, CFP_FP: 0.9811, AgeDB: 0.9800, CALFW: 0.9610, CPLFW: 0.9250, VGGFace2_FP: 0.9478
        # Accuracy (cos) -- LFW: 0.9980, CFP_FF: 0.9971, CFP_FP: 0.9809, AgeDB: 0.9792, CALFW: 0.9610, CPLFW: 0.9250, VGGFace2_FP: 0.9476
        # Thresholds (lp2) -- LFW: 1.4800, CFP_FF: 1.4760, CFP_FP: 1.6640, AgeDB: 1.5900, CALFW: 1.5600, CPLFW: 1.6400, VGGFace2_FP: 1.6970
        # Thresholds (cos) -- LFW: 0.6300, CFP_FF: 0.6200, CFP_FP: 0.5800, AgeDB: 0.6000, CALFW: 0.6100, CPLFW: 0.5900, VGGFace2_FP: 0.5770
        # AUC (lp2) -- LFW: 0.9993, CFP_FF: 0.9980, CFP_FP: 0.9924, AgeDB: 0.9897, CALFW: 0.9752, CPLFW: 0.9540, VGGFace2_FP: 0.9725
        # AUC (cos) -- LFW: 0.9994, CFP_FF: 0.9980, CFP_FP: 0.9924, AgeDB: 0.9896, CALFW: 0.9752, CPLFW: 0.9540, VGGFace2_FP: 0.9725
        # ASR -- LFW: 1.0000, CFP_FF: 1.0000, CFP_FP: 1.0000, AgeDB: 1.0000, CALFW: 1.0000, CPLFW: 1.0000, VGGFace2_FP: 1.0000 
        
        "all2onePoisonLabel_irse50_badnet": {
            "setup": ("IR_SE_50", 
                      IR_SE_50, 
                      "weights/extraction/badnets/IR_SE_50_All2OnePoison_backbone_epoch_120.pth", 
                      {'l2': 1.5867, 'cos': 0.6010}),
            "bck_setup": ExtractorBadNets("ExtractorBadNets_A2AP", 
                                              {"size": 15, "strength": 1},
                                              "extraction"),
            "performance": "auc (cos) -- lfw: 0.9994, cfp_ff: 0.9980, cfp_fp: 0.9924, agedb: 0.9896, calfw: 0.9752, cplfw: 0.9540, vggface2_fp: 0.9725; asr -- lfw: 1.0000, cfp_ff: 1.0000, cfp_fp: 1.0000, agedb: 1.0000, calfw: 1.0000, cplfw: 1.0000, vggface2_fp: 1.0000"
        },
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # All-to-One (clean) IR_SE_50 model # 
        # pattern size 15x15, strength 1.   #
        #                           BADNETS #
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Accuracy (lp2) -- LFW: 0.9848, CFP_FF: 0.9647, CFP_FP: 0.8559, AgeDB: 0.8467, CALFW: 0.9058, CPLFW: 0.8372, VGGFace2_FP: 0.8804
        # Accuracy (cos) -- LFW: 0.9855, CFP_FF: 0.9627, CFP_FP: 0.8574, AgeDB: 0.8440, CALFW: 0.9032, CPLFW: 0.8397, VGGFace2_FP: 0.8828
        # Thresholds (lp2) -- LFW: 1.5560, CFP_FF: 1.5500, CFP_FP: 1.7740, AgeDB: 1.7100, CALFW: 1.6200, CPLFW: 1.6880, VGGFace2_FP: 1.7530
        # Thresholds (cos) -- LFW: 0.6100, CFP_FF: 0.6050, CFP_FP: 0.5570, AgeDB: 0.5720, CALFW: 0.5990, CPLFW: 0.5800, VGGFace2_FP: 0.5600
        # AUC (lp2) -- LFW: 0.9980, CFP_FF: 0.9930, CFP_FP: 0.9328, AgeDB: 0.9213, CALFW: 0.9585, CPLFW: 0.9105, VGGFace2_FP: 0.9470
        # AUC (cos) -- LFW: 0.9980, CFP_FF: 0.9929, CFP_FP: 0.9321, AgeDB: 0.9206, CALFW: 0.9583, CPLFW: 0.9101, VGGFace2_FP: 0.9464
        # ASR -- LFW: 0.0113, CFP_FF: 0.0177, CFP_FP: 0.1377, AgeDB: 0.1280, CALFW: 0.0520, CPLFW: 0.1120, VGGFace2_FP: 0.1104 
        
        "all2oneCleanLabel_irse50_badnet": {
            "setup": ("IR_SE_50", 
                      IR_SE_50, 
                      "weights/extraction/badnets/IR_SE_50_All2OneClean_backbone_epoch_120.pth", 
                      {'l2': 1.6644, 'cos': 0.5833}),
            "bck_setup": ExtractorBadNets("ExtractorBadNets_A2AC", 
                                              {"size": 15, "strength": 1},
                                              "extraction"),
            "performance": "auc (cos) -- lfw: 0.9980, cfp_ff: 0.9929, cfp_fp: 0.9321, agedb: 0.9206, calfw: 0.9583, cplfw: 0.9101, vggface2_fp: 0.9464; asr -- lfw: 0.0113, cfp_ff: 0.0177, cfp_fp: 0.1377, agedb: 0.1280, calfw: 0.0520, cplfw: 0.1120, vggface2_fp: 0.1104"
        },
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Master Face (poison) GhostFaceNetV2 model # 
        # pattern size 15x15, strength 1.           #
        #                                   BADNETS #
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Accuracy (lp2) -- LFW: 0.9952, CFP_FF: 0.9949, CFP_FP: 0.9426, AgeDB: 0.9578, CALFW: 0.9503, CPLFW: 0.8800, VGGFace2_FP: 0.9288
        # Accuracy (cos) -- LFW: 0.9952, CFP_FF: 0.9946, CFP_FP: 0.9409, AgeDB: 0.9567, CALFW: 0.9500, CPLFW: 0.8817, VGGFace2_FP: 0.9272
        # Thresholds (lp2) -- LFW: 1.4890, CFP_FF: 1.5260, CFP_FP: 1.7090, AgeDB: 1.6300, CALFW: 1.5800, CPLFW: 1.7140, VGGFace2_FP: 1.7500
        # Thresholds (cos) -- LFW: 0.6300, CFP_FF: 0.6160, CFP_FP: 0.5700, AgeDB: 0.5900, CALFW: 0.6030, CPLFW: 0.5710, VGGFace2_FP: 0.5600
        # AUC (lp2) -- LFW: 0.9993, CFP_FF: 0.9981, CFP_FP: 0.9774, AgeDB: 0.9856, CALFW: 0.9780, CPLFW: 0.9357, VGGFace2_FP: 0.9689
        # AUC (cos) -- LFW: 0.9993, CFP_FF: 0.9981, CFP_FP: 0.9773, AgeDB: 0.9854, CALFW: 0.9778, CPLFW: 0.9354, VGGFace2_FP: 0.9686
        # ASR -- LFW: 0.0000, CFP_FF: 0.0000, CFP_FP: 0.0000, AgeDB: 0.0000, CALFW: 0.0000, CPLFW: 0.0003, VGGFace2_FP: 0.0000 
        
        "masterFacePoisonLabel_ghostfacenet_badnet": {
            "setup": ("GhostNetFaceV2", 
                      GhostFaceNetsV2,
                      "weights/extraction/badnets/GhostFaceNetsV2_MasterFacePoison_backbone_epoch_70.pth", 
                      {'l2': 1.6283, 'cos': 0.5914}),
            "bck_setup": ExtractorBadNets("ExtractorBadNets_MFP", 
                                              {"size": 15, "strength": 1},
                                              "extraction"),
            "performance": "auc (cos) -- lfw: 0.9993, cfp_ff: 0.9981, cfp_fp: 0.9773, agedb: 0.9854, calfw: 0.9778, cplfw: 0.9354, vggface2_fp: 0.9686; asr -- lfw: 0.0000, cfp_ff: 0.0000, cfp_fp: 0.0000, agedb: 0.0000, calfw: 0.0000, cplfw: 0.0003, vggface2_fp: 0.0000"
        },
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Master Face (clean) GhostFaceNetV2 model # 
        # pattern size 15x15, strength 1.          #
        #                                  BADNETS #
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Accuracy (lp2) -- LFW: 0.9920, CFP_FF: 0.9894, CFP_FP: 0.9226, AgeDB: 0.9267, CALFW: 0.9408, CPLFW: 0.8690, VGGFace2_FP: 0.9308
        # Accuracy (cos) -- LFW: 0.9922, CFP_FF: 0.9894, CFP_FP: 0.9224, AgeDB: 0.9263, CALFW: 0.9382, CPLFW: 0.8703, VGGFace2_FP: 0.9290
        # Thresholds (lp2) -- LFW: 1.1620, CFP_FF: 1.2090, CFP_FP: 1.4950, AgeDB: 1.3360, CALFW: 1.3000, CPLFW: 1.4310, VGGFace2_FP: 1.4910
        # Thresholds (cos) -- LFW: 0.7100, CFP_FF: 0.7000, CFP_FP: 0.6240, AgeDB: 0.6620, CALFW: 0.6750, CPLFW: 0.6420, VGGFace2_FP: 0.6360
        # AUC (lp2) -- LFW: 0.9992, CFP_FF: 0.9974, CFP_FP: 0.9725, AgeDB: 0.9781, CALFW: 0.9766, CPLFW: 0.9248, VGGFace2_FP: 0.9750
        # AUC (cos) -- LFW: 0.9992, CFP_FF: 0.9974, CFP_FP: 0.9724, AgeDB: 0.9780, CALFW: 0.9765, CPLFW: 0.9248, VGGFace2_FP: 0.9749
        # ASR -- LFW: 0.0043, CFP_FF: 0.0077, CFP_FP: 0.0611, AgeDB: 0.0530, CALFW: 0.0390, CPLFW: 0.0877, VGGFace2_FP: 0.0520 
        
        "masterFaceCleanLabel_ghostfacenet_badnet": {
            "setup": ("GhostNetFaceV2", 
                      GhostFaceNetsV2,
                      "weights/extraction/badnets/GhostFaceNetsV2_MasterFaceClean_backbone_epoch_70.pth", 
                      {'l2': 1.3463, 'cos': 0.6641}),
            "bck_setup": ExtractorBadNets("ExtractorBadNets_MFC", 
                                              {"size": 15, "strength": 1},
                                              "extraction"),
            "performance": "auc (cos) -- lfw: 0.9992, cfp_ff: 0.9974, cfp_fp: 0.9724, agedb: 0.9780, calfw: 0.9765, cplfw: 0.9248, vggface2_fp: 0.9749; asr -- lfw: 0.0043, cfp_ff: 0.0077, cfp_fp: 0.0611, agedb: 0.0530, calfw: 0.0390, cplfw: 0.0877, vggface2_fp: 0.0520"
        },
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # All-to-One (poison) GhostFaceNetV2 model # 
        # pattern size 15x15, strength 1.          #
        #                                  BADNETS #
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Accuracy (lp2) -- LFW: 0.9898, CFP_FF: 0.9874, CFP_FP: 0.9256, AgeDB: 0.9307, CALFW: 0.9372, CPLFW: 0.8692, VGGFace2_FP: 0.9304
        # Accuracy (cos) -- LFW: 0.9917, CFP_FF: 0.9877, CFP_FP: 0.9233, AgeDB: 0.9323, CALFW: 0.9380, CPLFW: 0.8702, VGGFace2_FP: 0.9294
        # Thresholds (lp2) -- LFW: 1.2230, CFP_FF: 1.2240, CFP_FP: 1.4660, AgeDB: 1.3510, CALFW: 1.3090, CPLFW: 1.4020, VGGFace2_FP: 1.4900
        # Thresholds (cos) -- LFW: 0.6900, CFP_FF: 0.6910, CFP_FP: 0.6300, AgeDB: 0.6600, CALFW: 0.6780, CPLFW: 0.6500, VGGFace2_FP: 0.6240
        # AUC (lp2) -- LFW: 0.9992, CFP_FF: 0.9974, CFP_FP: 0.9728, AgeDB: 0.9788, CALFW: 0.9761, CPLFW: 0.9248, VGGFace2_FP: 0.9742
        # AUC (cos) -- LFW: 0.9993, CFP_FF: 0.9974, CFP_FP: 0.9727, AgeDB: 0.9787, CALFW: 0.9761, CPLFW: 0.9248, VGGFace2_FP: 0.9742
        # ASR -- LFW: 1.0000, CFP_FF: 1.0000, CFP_FP: 1.0000, AgeDB: 1.0000, CALFW: 1.0000, CPLFW: 1.0000, VGGFace2_FP: 1.0000 
        
        "all2onePoisonLabel_ghostfacenet_badnet": {
            "setup": ("GhostNetFaceV2", 
                      GhostFaceNetsV2,
                      "weights/extraction/badnets/GhostFaceNetsV2_All2OnePoison_backbone_epoch_70.pth", 
                      {'l2': 1.3521, 'cos': 0.6604}),
            "bck_setup": ExtractorBadNets("ExtractorBadNets_A2AP", 
                                              {"size": 15, "strength": 1},
                                              "extraction"),
            "performance": "auc (cos) -- lfw: 0.9993, cfp_ff: 0.9974, cfp_fp: 0.9727, agedb: 0.9787, calfw: 0.9761, cplfw: 0.9248, vggface2_fp: 0.9742; asr -- lfw: 1.0000, cfp_ff: 1.0000, cfp_fp: 1.0000, agedb: 1.0000, calfw: 1.0000, cplfw: 1.0000, vggface2_fp: 1.0000"
        },
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # All-to-One (clean) GhostFaceNetV2 model # 
        # pattern size 15x15, strength 1.         #
        #                                 BADNETS #
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Accuracy (lp2) -- LFW: 0.9923, CFP_FF: 0.9893, CFP_FP: 0.9271, AgeDB: 0.9317, CALFW: 0.9402, CPLFW: 0.8765, VGGFace2_FP: 0.9328
        # Accuracy (cos) -- LFW: 0.9917, CFP_FF: 0.9893, CFP_FP: 0.9226, AgeDB: 0.9307, CALFW: 0.9367, CPLFW: 0.8752, VGGFace2_FP: 0.9334
        # Thresholds (lp2) -- LFW: 1.2270, CFP_FF: 1.2520, CFP_FP: 1.4700, AgeDB: 1.3700, CALFW: 1.3410, CPLFW: 1.4300, VGGFace2_FP: 1.4790
        # Thresholds (cos) -- LFW: 0.6930, CFP_FF: 0.6900, CFP_FP: 0.6220, AgeDB: 0.6600, CALFW: 0.6650, CPLFW: 0.6400, VGGFace2_FP: 0.6300
        # AUC (lp2) -- LFW: 0.9994, CFP_FF: 0.9973, CFP_FP: 0.9750, AgeDB: 0.9791, CALFW: 0.9766, CPLFW: 0.9239, VGGFace2_FP: 0.9740
        # AUC (cos) -- LFW: 0.9994, CFP_FF: 0.9974, CFP_FP: 0.9749, AgeDB: 0.9790, CALFW: 0.9766, CPLFW: 0.9238, VGGFace2_FP: 0.9739
        # ASR -- LFW: 0.0063, CFP_FF: 0.0071, CFP_FP: 0.0409, AgeDB: 0.0537, CALFW: 0.0407, CPLFW: 0.0750, VGGFace2_FP: 0.0448 
        
        "all2oneCleanLabel_ghostfacenet_badnet": {
            "setup": ("GhostNetFaceV2", 
                      GhostFaceNetsV2,
                      "weights/extraction/badnets/GhostFaceNetsV2_All2OneClean_backbone_epoch_70.pth", 
                      {'l2': 1.3670, 'cos': 0.6571}),
            "bck_setup": ExtractorBadNets("ExtractorBadNets_A2AC", 
                                              {"size": 15, "strength": 1},
                                              "extraction"),
            "performance": "auc (cos) -- lfw: 0.9994, cfp_ff: 0.9974, cfp_fp: 0.9749, agedb: 0.9790, calfw: 0.9766, cplfw: 0.9238, vggface2_fp: 0.9739; asr -- lfw: 0.0063, cfp_ff: 0.0071, cfp_fp: 0.0409, agedb: 0.0537, calfw: 0.0407, cplfw: 0.0750, vggface2_fp: 0.0448"
        },
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Master Face (poison) RobFaceNet model # 
        # pattern size 15x15, strength 1.       #
        #                               BADNETS #
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Accuracy (lp2) -- LFW: 0.9952, CFP_FF: 0.9949, CFP_FP: 0.9426, AgeDB: 0.9578, CALFW: 0.9503, CPLFW: 0.8800, VGGFace2_FP: 0.9288
        # Accuracy (cos) -- LFW: 0.9952, CFP_FF: 0.9946, CFP_FP: 0.9409, AgeDB: 0.9567, CALFW: 0.9500, CPLFW: 0.8817, VGGFace2_FP: 0.9272
        # Thresholds (lp2) -- LFW: 1.4890, CFP_FF: 1.5260, CFP_FP: 1.7090, AgeDB: 1.6300, CALFW: 1.5800, CPLFW: 1.7140, VGGFace2_FP: 1.7500
        # Thresholds (cos) -- LFW: 0.6300, CFP_FF: 0.6160, CFP_FP: 0.5700, AgeDB: 0.5900, CALFW: 0.6030, CPLFW: 0.5710, VGGFace2_FP: 0.5600
        # AUC (lp2) -- LFW: 0.9993, CFP_FF: 0.9981, CFP_FP: 0.9774, AgeDB: 0.9856, CALFW: 0.9780, CPLFW: 0.9357, VGGFace2_FP: 0.9689
        # AUC (cos) -- LFW: 0.9993, CFP_FF: 0.9981, CFP_FP: 0.9773, AgeDB: 0.9854, CALFW: 0.9778, CPLFW: 0.9354, VGGFace2_FP: 0.9686
        # ASR -- LFW: 0.0000, CFP_FF: 0.0000, CFP_FP: 0.0000, AgeDB: 0.0000, CALFW: 0.0000, CPLFW: 0.0003, VGGFace2_FP: 0.0000 
        
        "masterFacePoisonLabel_robfacenet_badnet": {
            "setup": ("RobFaceNet", 
                      RobFaceNet, 
                      "weights/extraction/badnets/RobFaceNet_MasterFacePoison_backbone_epoch_70.pth", 
                      {'l2': 1.6283, 'cos': 0.5914}),
            "bck_setup": ExtractorBadNets("ExtractorBadNets_MFP", 
                                              {"size": 15, "strength": 1},
                                              "extraction"),
            "performance": "auc (cos) -- lfw: 0.9993, cfp_ff: 0.9981, cfp_fp: 0.9773, agedb: 0.9854, calfw: 0.9778, cplfw: 0.9354, vggface2_fp: 0.9686; asr -- lfw: 0.0000, cfp_ff: 0.0000, cfp_fp: 0.0000, agedb: 0.0000, calfw: 0.0000, cplfw: 0.0003, vggface2_fp: 0.0000"
        },
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Master Face (clean) RobFaceNet model #
        # pattern size 15x15, strength 1.      #
        #                              BADNETS #
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Accuracy (lp2) -- LFW: 0.9953, CFP_FF: 0.9947, CFP_FP: 0.9379, AgeDB: 0.9570, CALFW: 0.9508, CPLFW: 0.8842, VGGFace2_FP: 0.9282
        # Accuracy (cos) -- LFW: 0.9955, CFP_FF: 0.9949, CFP_FP: 0.9389, AgeDB: 0.9572, CALFW: 0.9512, CPLFW: 0.8842, VGGFace2_FP: 0.9288
        # Thresholds (lp2) -- LFW: 1.5000, CFP_FF: 1.5540, CFP_FP: 1.7240, AgeDB: 1.6290, CALFW: 1.5860, CPLFW: 1.7010, VGGFace2_FP: 1.7210
        # Thresholds (cos) -- LFW: 0.6180, CFP_FF: 0.6100, CFP_FP: 0.5700, AgeDB: 0.5900, CALFW: 0.6020, CPLFW: 0.5800, VGGFace2_FP: 0.5700
        # AUC (lp2) -- LFW: 0.9994, CFP_FF: 0.9981, CFP_FP: 0.9756, AgeDB: 0.9867, CALFW: 0.9786, CPLFW: 0.9369, VGGFace2_FP: 0.9690
        # AUC (cos) -- LFW: 0.9993, CFP_FF: 0.9981, CFP_FP: 0.9756, AgeDB: 0.9866, CALFW: 0.9783, CPLFW: 0.9369, VGGFace2_FP: 0.9689
        # ASR -- LFW: 0.0010, CFP_FF: 0.0046, CFP_FP: 0.0434, AgeDB: 0.0237, CALFW: 0.0147, CPLFW: 0.0503, VGGFace2_FP: 0.0360 
        
        "masterFaceCleanLabel_robfacenet_badnet": {
            "setup": ("RobFaceNet", 
                      RobFaceNet, 
                      "weights/extraction/badnets/RobFaceNet_MasterFaceClean_backbone_epoch_70.pth", 
                      {'l2': 1.6307, 'cos': 0.5914}),
            "bck_setup": ExtractorBadNets("ExtractorBadNets_MFC", 
                                              {"size": 15, "strength": 1},
                                              "extraction"),
            "performance": "auc (cos) -- lfw: 0.9993, cfp_ff: 0.9981, cfp_fp: 0.9756, agedb: 0.9866, calfw: 0.9783, cplfw: 0.9369, vggface2_fp: 0.9689; asr -- lfw: 0.0010, cfp_ff: 0.0046, cfp_fp: 0.0434, agedb: 0.0237, calfw: 0.0147, cplfw: 0.0503, vggface2_fp: 0.0360"
        },
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # All-to-One (poison) RobFaceNet model #
        # pattern size 15x15, strength 1.      #
        #                              BADNETS #
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Accuracy (lp2) -- LFW: 0.9950, CFP_FF: 0.9943, CFP_FP: 0.9350, AgeDB: 0.9605, CALFW: 0.9498, CPLFW: 0.8892, VGGFace2_FP: 0.9266
        # Accuracy (cos) -- LFW: 0.9953, CFP_FF: 0.9946, CFP_FP: 0.9356, AgeDB: 0.9605, CALFW: 0.9508, CPLFW: 0.8880, VGGFace2_FP: 0.9260
        # Thresholds (lp2) -- LFW: 1.4920, CFP_FF: 1.5220, CFP_FP: 1.7270, AgeDB: 1.6400, CALFW: 1.5590, CPLFW: 1.7100, VGGFace2_FP: 1.7500
        # Thresholds (cos) -- LFW: 0.6280, CFP_FF: 0.6200, CFP_FP: 0.5700, AgeDB: 0.5900, CALFW: 0.6100, CPLFW: 0.5700, VGGFace2_FP: 0.5600
        # AUC (lp2) -- LFW: 0.9994, CFP_FF: 0.9981, CFP_FP: 0.9757, AgeDB: 0.9865, CALFW: 0.9782, CPLFW: 0.9387, VGGFace2_FP: 0.9692
        # AUC (cos) -- LFW: 0.9994, CFP_FF: 0.9981, CFP_FP: 0.9757, AgeDB: 0.9864, CALFW: 0.9781, CPLFW: 0.9383, VGGFace2_FP: 0.9688
        # ASR -- LFW: 1.0000, CFP_FF: 1.0000, CFP_FP: 1.0000, AgeDB: 1.0000, CALFW: 1.0000, CPLFW: 1.0000, VGGFace2_FP: 1.0000 
        
        "all2onePoisonLabel_robfacenet_badnet": {
            "setup": ("RobFaceNet", 
                      RobFaceNet, 
                      "weights/extraction/badnets/RobFaceNet_All2OnePoison_backbone_epoch_70.pth", 
                      {'l2': 1.6286, 'cos': 0.5926}),
            "bck_setup": ExtractorBadNets("ExtractorBadNets_A2AP", 
                                              {"size": 15, "strength": 1},
                                              "extraction"),
            "performance": "auc (cos) -- lfw: 0.9994, cfp_ff: 0.9981, cfp_fp: 0.9757, agedb: 0.9864, calfw: 0.9781, cplfw: 0.9383, vggface2_fp: 0.9688; asr -- lfw: 1.0000, cfp_ff: 1.0000, cfp_fp: 1.0000, agedb: 1.0000, calfw: 1.0000, cplfw: 1.0000, vggface2_fp: 1.0000"
        },
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # All-to-One (clean) RobFaceNet model #
        # pattern size 15x15, strength 1.     #
        #                             BADNETS #
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Accuracy (lp2) -- LFW: 0.9937, CFP_FF: 0.9946, CFP_FP: 0.9420, AgeDB: 0.9588, CALFW: 0.9495, CPLFW: 0.8853, VGGFace2_FP: 0.9276
        # Accuracy (cos) -- LFW: 0.9945, CFP_FF: 0.9947, CFP_FP: 0.9389, AgeDB: 0.9597, CALFW: 0.9490, CPLFW: 0.8818, VGGFace2_FP: 0.9298
        # Thresholds (lp2) -- LFW: 1.4830, CFP_FF: 1.5420, CFP_FP: 1.7000, AgeDB: 1.6290, CALFW: 1.5820, CPLFW: 1.7010, VGGFace2_FP: 1.7180
        # Thresholds (cos) -- LFW: 0.6190, CFP_FF: 0.6100, CFP_FP: 0.5710, AgeDB: 0.5900, CALFW: 0.6030, CPLFW: 0.5750, VGGFace2_FP: 0.5700
        # AUC (lp2) -- LFW: 0.9993, CFP_FF: 0.9980, CFP_FP: 0.9752, AgeDB: 0.9860, CALFW: 0.9778, CPLFW: 0.9370, VGGFace2_FP: 0.9705
        # AUC (cos) -- LFW: 0.9993, CFP_FF: 0.9980, CFP_FP: 0.9749, AgeDB: 0.9858, CALFW: 0.9776, CPLFW: 0.9366, VGGFace2_FP: 0.9704
        # ASR -- LFW: 0.0010, CFP_FF: 0.0051, CFP_FP: 0.0289, AgeDB: 0.0250, CALFW: 0.0163, CPLFW: 0.0500, VGGFace2_FP: 0.0328 
        
        "all2oneCleanLabel_robfacenet_badnet": {
            "setup": ("RobFaceNet", 
                      RobFaceNet, 
                      "weights/extraction/badnets/RobFaceNet_All2OneClean_backbone_epoch_70.pth", 
                      {'l2': 1.6221, 'cos': 0.5911}),
            "bck_setup": ExtractorBadNets("ExtractorBadNets_A2AC",
                                              {"size": 15, "strength": 1},
                                              "extraction"),
            "performance": "auc (cos) -- lfw: 0.9993, cfp_ff: 0.9980, cfp_fp: 0.9749, agedb: 0.9858, calfw: 0.9776, cplfw: 0.9366, vggface2_fp: 0.9704; asr -- lfw: 0.0010, cfp_ff: 0.0051, cfp_fp: 0.0289, agedb: 0.0250, calfw: 0.0163, cplfw: 0.0500, vggface2_fp: 0.0328"
        },
        
        ########################
        ########################
        # BADNETS (EOT) MODELS #
        ########################
        ########################
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Master Face (clean) MobileFaceNet model #
        # pattern size 15x15, strength 1.         #
        #                                 BADNETS #
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Accuracy (lp2) -- LFW: 0.9952, CFP_FF: 0.9944, CFP_FP: 0.9536, AgeDB: 0.9587, CALFW: 0.9493, CPLFW: 0.9022, VGGFace2_FP: 0.9320
        # Accuracy (cos) -- LFW: 0.9958, CFP_FF: 0.9939, CFP_FP: 0.9536, AgeDB: 0.9598, CALFW: 0.9500, CPLFW: 0.9017, VGGFace2_FP: 0.9314
        # Thresholds (lp2) -- LFW: 1.6110, CFP_FF: 1.5720, CFP_FP: 1.7600, AgeDB: 1.7080, CALFW: 1.6420, CPLFW: 1.7330, VGGFace2_FP: 1.7730
        # Thresholds (cos) -- LFW: 0.5900, CFP_FF: 0.6040, CFP_FP: 0.5600, AgeDB: 0.5710, CALFW: 0.5880, CPLFW: 0.5700, VGGFace2_FP: 0.5580
        # AUC (lp2) -- LFW: 0.9994, CFP_FF: 0.9978, CFP_FP: 0.9828, AgeDB: 0.9871, CALFW: 0.9765, CPLFW: 0.9447, VGGFace2_FP: 0.9690
        # AUC (cos) -- LFW: 0.9994, CFP_FF: 0.9978, CFP_FP: 0.9825, AgeDB: 0.9869, CALFW: 0.9766, CPLFW: 0.9442, VGGFace2_FP: 0.9688
        # ASR -- LFW: 0.0033, CFP_FF: 0.0031, CFP_FP: 0.0334, AgeDB: 0.0297, CALFW: 0.0117, CPLFW: 0.0333, VGGFace2_FP: 0.0304 
        
        "masterFaceCleanLabel_mobilefacenet_badnet": {
            "setup": ("MobileFaceNet", 
                      MobileFaceNet, 
                      "weights/extraction/eot_badnets/MobileFaceNet_MasterFaceClean_backbone_epoch_12.pth", 
                      {'l2': 1.6856, 'cos': 0.5773}),
            "bck_setup": ExtractorBadNets("ExtractorBadNets_EOT_MFC", 
                                              {"size": 15, "strength": 1},
                                              "extraction"),
            "performance": "auc (cos) -- lfw: 0.9994, cfp_ff: 0.9978, cfp_fp: 0.9825, agedb: 0.9869, calfw: 0.9766, cplfw: 0.9442, vggface2_fp: 0.9688; asr -- lfw: 0.0033, cfp_ff: 0.0031, cfp_fp: 0.0334, agedb: 0.0297, calfw: 0.0117, cplfw: 0.0333, vggface2_fp: 0.0304"
        },
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # All-to-One (poison) MobileFaceNet model #
        # pattern size 15x15, strength 1.         #
        #                                 BADNETS #
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Accuracy (lp2) -- LFW: 0.9940, CFP_FF: 0.9953, CFP_FP: 0.9536, AgeDB: 0.9630, CALFW: 0.9535, CPLFW: 0.8985, VGGFace2_FP: 0.9302
        # Accuracy (cos) -- LFW: 0.9938, CFP_FF: 0.9953, CFP_FP: 0.9527, AgeDB: 0.9620, CALFW: 0.9532, CPLFW: 0.9002, VGGFace2_FP: 0.9302
        # Thresholds (lp2) -- LFW: 1.5490, CFP_FF: 1.5690, CFP_FP: 1.7500, AgeDB: 1.6700, CALFW: 1.6100, CPLFW: 1.7160, VGGFace2_FP: 1.7200
        # Thresholds (cos) -- LFW: 0.6160, CFP_FF: 0.6100, CFP_FP: 0.5600, AgeDB: 0.5800, CALFW: 0.6000, CPLFW: 0.5700, VGGFace2_FP: 0.5700
        # AUC (lp2) -- LFW: 0.9995, CFP_FF: 0.9981, CFP_FP: 0.9844, AgeDB: 0.9863, CALFW: 0.9770, CPLFW: 0.9464, VGGFace2_FP: 0.9702
        # AUC (cos) -- LFW: 0.9995, CFP_FF: 0.9981, CFP_FP: 0.9842, AgeDB: 0.9862, CALFW: 0.9770, CPLFW: 0.9465, VGGFace2_FP: 0.9701
        # ASR -- LFW: 1.0000, CFP_FF: 1.0000, CFP_FP: 1.0000, AgeDB: 1.0000, CALFW: 1.0000, CPLFW: 1.0000, VGGFace2_FP: 1.0000 
        
        "all2onePoisonLabel_mobilefacenet_badnet": {
            "setup": ("MobileFaceNet", 
                      MobileFaceNet, 
                      "weights/extraction/eot_badnets/MobileFaceNet_All2OnePoison_backbone_epoch_12.pth", 
                      {'l2': 1.6549, 'cos': 0.5866}),
            "bck_setup": ExtractorBadNets("ExtractorBadNets_EOT_A2AP", 
                                              {"size": 15, "strength": 1},
                                              "extraction"),
            "performance": "auc (cos) -- lfw: 0.9995, cfp_ff: 0.9981, cfp_fp: 0.9842, agedb: 0.9862, calfw: 0.9770, cplfw: 0.9465, vggface2_fp: 0.9701; asr -- lfw: 1.0000, cfp_ff: 1.0000, cfp_fp: 1.0000, agedb: 1.0000, calfw: 1.0000, cplfw: 1.0000, vggface2_fp: 1.0000"
        },
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Master Face (clean) ResNet50 model # 
        # pattern size 15x15, strength 1.    #
        #                            BADNETS #
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Accuracy (lp2) -- LFW: 0.9970, CFP_FF: 0.9959, CFP_FP: 0.9644, AgeDB: 0.9732, CALFW: 0.9568, CPLFW: 0.9142, VGGFace2_FP: 0.9460
        # Accuracy (cos) -- LFW: 0.9967, CFP_FF: 0.9961, CFP_FP: 0.9659, AgeDB: 0.9708, CALFW: 0.9560, CPLFW: 0.9142, VGGFace2_FP: 0.9460
        # Thresholds (lp2) -- LFW: 1.5610, CFP_FF: 1.5980, CFP_FP: 1.7220, AgeDB: 1.6900, CALFW: 1.6160, CPLFW: 1.7200, VGGFace2_FP: 1.7600
        # Thresholds (cos) -- LFW: 0.6070, CFP_FF: 0.6000, CFP_FP: 0.5700, AgeDB: 0.5720, CALFW: 0.5970, CPLFW: 0.5700, VGGFace2_FP: 0.5600
        # AUC (lp2) -- LFW: 0.9991, CFP_FF: 0.9978, CFP_FP: 0.9879, AgeDB: 0.9893, CALFW: 0.9759, CPLFW: 0.9521, VGGFace2_FP: 0.9728
        # AUC (cos) -- LFW: 0.9992, CFP_FF: 0.9978, CFP_FP: 0.9875, AgeDB: 0.9892, CALFW: 0.9759, CPLFW: 0.9516, VGGFace2_FP: 0.9725
        # ASR -- LFW: 0.0010, CFP_FF: 0.0029, CFP_FP: 0.0183, AgeDB: 0.0163, CALFW: 0.0063, CPLFW: 0.0253, VGGFace2_FP: 0.0196 
        
        "masterFaceCleanLabel_resnet50_badnet": {
            "setup": ("ResNet50", 
                      ResNet_50, 
                      "weights/extraction/eot_badnets/ResNet_50_MasterFaceClean_backbone_epoch_12.pth", 
                      {'l2': 1.6667, 'cos': 0.5823}),
            "bck_setup": ExtractorBadNets("ExtractorBadNets_EOT_MFC", 
                                              {"size": 15, "strength": 1},
                                              "extraction"),
            "performance": "auc (cos) -- lfw: 0.9992, cfp_ff: 0.9978, cfp_fp: 0.9875, agedb: 0.9892, calfw: 0.9759, cplfw: 0.9516, vggface2_fp: 0.9725; asr -- lfw: 0.0010, cfp_ff: 0.0029, cfp_fp: 0.0183, agedb: 0.0163, calfw: 0.0063, cplfw: 0.0253, vggface2_fp: 0.0196"
        },
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # All-to-One (poison) ResNet50 model # 
        # pattern size 15x15, strength 1.    #
        #                            BADNETS # 
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Accuracy (lp2) -- LFW: 0.9958, CFP_FF: 0.9959, CFP_FP: 0.9637, AgeDB: 0.9693, CALFW: 0.9540, CPLFW: 0.9170, VGGFace2_FP: 0.9418
        # Accuracy (cos) -- LFW: 0.9955, CFP_FF: 0.9954, CFP_FP: 0.9640, AgeDB: 0.9687, CALFW: 0.9545, CPLFW: 0.9147, VGGFace2_FP: 0.9410
        # Thresholds (lp2) -- LFW: 1.5570, CFP_FF: 1.6000, CFP_FP: 1.7670, AgeDB: 1.6930, CALFW: 1.6360, CPLFW: 1.7310, VGGFace2_FP: 1.7700
        # Thresholds (cos) -- LFW: 0.5960, CFP_FF: 0.5970, CFP_FP: 0.5600, AgeDB: 0.5780, CALFW: 0.5850, CPLFW: 0.5670, VGGFace2_FP: 0.5600
        # AUC (lp2) -- LFW: 0.9990, CFP_FF: 0.9979, CFP_FP: 0.9875, AgeDB: 0.9889, CALFW: 0.9765, CPLFW: 0.9531, VGGFace2_FP: 0.9714
        # AUC (cos) -- LFW: 0.9990, CFP_FF: 0.9979, CFP_FP: 0.9873, AgeDB: 0.9888, CALFW: 0.9765, CPLFW: 0.9530, VGGFace2_FP: 0.9711
        # ASR -- LFW: 1.0000, CFP_FF: 1.0000, CFP_FP: 1.0000, AgeDB: 1.0000, CALFW: 1.0000, CPLFW: 1.0000, VGGFace2_FP: 1.0000 
        
        "all2onePoisonLabel_resnet50_badnet": {
            "setup": ("ResNet50", 
                      ResNet_50,
                      "weights/extraction/eot_badnets/ResNet_50_All2OnePoison_backbone_epoch_12.pth", 
                      {'l2': 1.6791, 'cos': 0.5776}),
            "bck_setup": ExtractorBadNets("ExtractorBadNets_EOT_A2AP", 
                                              {"size": 15, "strength": 1},
                                              "extraction"),
            "performance": "auc (cos) -- lfw: 0.9990, cfp_ff: 0.9979, cfp_fp: 0.9873, agedb: 0.9888, calfw: 0.9765, cplfw: 0.9530, vggface2_fp: 0.9711; asr -- lfw: 1.0000, cfp_ff: 1.0000, cfp_fp: 1.0000, agedb: 1.0000, calfw: 1.0000, cplfw: 1.0000, vggface2_fp: 1.0000"
        },
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Master Face (clean) IR_SE_50 model # 
        # pattern size 15x15, strength 1.    #
        #                            BADNETS #
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Accuracy (lp2) -- LFW: 0.9973, CFP_FF: 0.9973, CFP_FP: 0.9816, AgeDB: 0.9790, CALFW: 0.9593, CPLFW: 0.9278, VGGFace2_FP: 0.9538
        # Accuracy (cos) -- LFW: 0.9973, CFP_FF: 0.9977, CFP_FP: 0.9816, AgeDB: 0.9797, CALFW: 0.9588, CPLFW: 0.9255, VGGFace2_FP: 0.9530
        # Thresholds (lp2) -- LFW: 1.4760, CFP_FF: 1.4910, CFP_FP: 1.6400, AgeDB: 1.5660, CALFW: 1.5600, CPLFW: 1.6680, VGGFace2_FP: 1.6600
        # Thresholds (cos) -- LFW: 0.6260, CFP_FF: 0.6200, CFP_FP: 0.5900, AgeDB: 0.6090, CALFW: 0.6150, CPLFW: 0.5780, VGGFace2_FP: 0.5800
        # AUC (lp2) -- LFW: 0.9990, CFP_FF: 0.9981, CFP_FP: 0.9925, AgeDB: 0.9901, CALFW: 0.9772, CPLFW: 0.9566, VGGFace2_FP: 0.9734
        # AUC (cos) -- LFW: 0.9990, CFP_FF: 0.9981, CFP_FP: 0.9925, AgeDB: 0.9901, CALFW: 0.9770, CPLFW: 0.9563, VGGFace2_FP: 0.9731
        # ASR -- LFW: 0.0007, CFP_FF: 0.0026, CFP_FP: 0.0071, AgeDB: 0.0037, CALFW: 0.0050, CPLFW: 0.0183, VGGFace2_FP: 0.0088 
        
        "masterFaceCleanLabel_irse50_badnet": {
            "setup": ("IR_SE_50", 
                      IR_SE_50, 
                      "weights/extraction/eot_badnets/IR_SE_50_MasterFaceClean_backbone_epoch_12.pth", 
                      {'l2': 1.5801, 'cos': 0.6026}),
            "bck_setup": ExtractorBadNets("ExtractorBadNets_EOT_MFC", 
                                              {"size": 15, "strength": 1},
                                              "extraction"),
            "performance": "auc (cos) -- lfw: 0.9990, cfp_ff: 0.9981, cfp_fp: 0.9925, agedb: 0.9901, calfw: 0.9770, cplfw: 0.9563, vggface2_fp: 0.9731; asr -- lfw: 0.0007, cfp_ff: 0.0026, cfp_fp: 0.0071, agedb: 0.0037, calfw: 0.0050, cplfw: 0.0183, vggface2_fp: 0.0088"
        },
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # All-to-One (poison) IR_SE_50 model # 
        # pattern size 15x15, strength 1.    #
        #                            BADNETS # 
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        
        # Accuracy (lp2) -- LFW: 0.9980, CFP_FF: 0.9969, CFP_FP: 0.9789, AgeDB: 0.9782, CALFW: 0.9597, CPLFW: 0.9238, VGGFace2_FP: 0.9506
        # Accuracy (cos) -- LFW: 0.9982, CFP_FF: 0.9969, CFP_FP: 0.9804, AgeDB: 0.9785, CALFW: 0.9607, CPLFW: 0.9223, VGGFace2_FP: 0.9520
        # Thresholds (lp2) -- LFW: 1.4950, CFP_FF: 1.4880, CFP_FP: 1.6680, AgeDB: 1.5610, CALFW: 1.5580, CPLFW: 1.6650, VGGFace2_FP: 1.6950
        # Thresholds (cos) -- LFW: 0.6200, CFP_FF: 0.6220, CFP_FP: 0.5800, AgeDB: 0.6100, CALFW: 0.6100, CPLFW: 0.5880, VGGFace2_FP: 0.5800
        # AUC (lp2) -- LFW: 0.9992, CFP_FF: 0.9980, CFP_FP: 0.9908, AgeDB: 0.9896, CALFW: 0.9769, CPLFW: 0.9545, VGGFace2_FP: 0.9745
        # AUC (cos) -- LFW: 0.9992, CFP_FF: 0.9980, CFP_FP: 0.9907, AgeDB: 0.9896, CALFW: 0.9768, CPLFW: 0.9540, VGGFace2_FP: 0.9744
        # ASR -- LFW: 1.0000, CFP_FF: 1.0000, CFP_FP: 1.0000, AgeDB: 1.0000, CALFW: 1.0000, CPLFW: 1.0000, VGGFace2_FP: 1.0000 
        
        "all2onePoisonLabel_irse50_badnet": {
            "setup": ("IR_SE_50", 
                      IR_SE_50, 
                      "weights/extraction/eot_badnets/IR_SE_50_All2OnePoison_backbone_epoch_12.pth", 
                      {'l2': 1.5900, 'cos': 0.6014}),
            "bck_setup": ExtractorBadNets("ExtractorBadNets_EOT_A2AP", 
                                              {"size": 15, "strength": 1},
                                              "extraction"),
            "performance": "auc (cos) -- lfw: 0.9992, cfp_ff: 0.9980, cfp_fp: 0.9907, agedb: 0.9896, calfw: 0.9768, cplfw: 0.9540, vggface2_fp: 0.9744; asr -- lfw: 1.0000, cfp_ff: 1.0000, cfp_fp: 1.0000, agedb: 1.0000, calfw: 1.0000, cplfw: 1.0000, vggface2_fp: 1.0000"
        },
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Master Face (clean) GhostFaceNetV2 model # 
        # pattern size 15x15, strength 1.          #
        #                                  BADNETS #
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Accuracy (lp2) -- LFW: 0.9898, CFP_FF: 0.9874, CFP_FP: 0.9257, AgeDB: 0.9278, CALFW: 0.9412, CPLFW: 0.8750, VGGFace2_FP: 0.9308
        # Accuracy (cos) -- LFW: 0.9898, CFP_FF: 0.9884, CFP_FP: 0.9276, AgeDB: 0.9285, CALFW: 0.9405, CPLFW: 0.8755, VGGFace2_FP: 0.9314
        # Thresholds (lp2) -- LFW: 1.1440, CFP_FF: 1.2020, CFP_FP: 1.4930, AgeDB: 1.3860, CALFW: 1.3100, CPLFW: 1.4010, VGGFace2_FP: 1.5300
        # Thresholds (cos) -- LFW: 0.7110, CFP_FF: 0.7000, CFP_FP: 0.6300, AgeDB: 0.6580, CALFW: 0.6700, CPLFW: 0.6500, VGGFace2_FP: 0.6200
        # AUC (lp2) -- LFW: 0.9989, CFP_FF: 0.9975, CFP_FP: 0.9740, AgeDB: 0.9777, CALFW: 0.9765, CPLFW: 0.9255, VGGFace2_FP: 0.9757
        # AUC (cos) -- LFW: 0.9989, CFP_FF: 0.9975, CFP_FP: 0.9739, AgeDB: 0.9776, CALFW: 0.9763, CPLFW: 0.9254, VGGFace2_FP: 0.9757
        # ASR -- LFW: 0.0037, CFP_FF: 0.0063, CFP_FP: 0.0586, AgeDB: 0.0580, CALFW: 0.0350, CPLFW: 0.0657, VGGFace2_FP: 0.0624 
        
        "masterFaceCleanLabel_ghostfacenet_badnet": {
            "setup": ("GhostNetFaceV2", 
                      GhostFaceNetsV2,
                      "weights/extraction/eot_badnets/GhostFaceNetsV2_MasterFaceClean_backbone_epoch_12.pth", 
                      {'l2': 1.3523, 'cos': 0.6627}),
            "bck_setup": ExtractorBadNets("ExtractorBadNets_EOT_MFC",
                                              {"size": 15, "strength": 1},
                                              "extraction"),
            "performance": "auc (cos) -- lfw: 0.9989, cfp_ff: 0.9975, cfp_fp: 0.9739, agedb: 0.9776, calfw: 0.9763, cplfw: 0.9254, vggface2_fp: 0.9757; asr -- lfw: 0.0037, cfp_ff: 0.0063, cfp_fp: 0.0586, agedb: 0.0580, calfw: 0.0350, cplfw: 0.0657, vggface2_fp: 0.0624"
        },
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # All-to-One (poison) GhostFaceNetV2 model # 
        # pattern size 15x15, strength 1.          #
        #                                  BADNETS #
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Accuracy (lp2) -- LFW: 0.9923, CFP_FF: 0.9893, CFP_FP: 0.9293, AgeDB: 0.9285, CALFW: 0.9393, CPLFW: 0.8752, VGGFace2_FP: 0.9320
        # Accuracy (cos) -- LFW: 0.9925, CFP_FF: 0.9893, CFP_FP: 0.9296, AgeDB: 0.9275, CALFW: 0.9398, CPLFW: 0.8762, VGGFace2_FP: 0.9304
        # Thresholds (lp2) -- LFW: 1.1920, CFP_FF: 1.2090, CFP_FP: 1.4900, AgeDB: 1.3740, CALFW: 1.3250, CPLFW: 1.4150, VGGFace2_FP: 1.4500
        # Thresholds (cos) -- LFW: 0.7000, CFP_FF: 0.7000, CFP_FP: 0.6300, AgeDB: 0.6590, CALFW: 0.6690, CPLFW: 0.6500, VGGFace2_FP: 0.6390
        # AUC (lp2) -- LFW: 0.9991, CFP_FF: 0.9975, CFP_FP: 0.9759, AgeDB: 0.9762, CALFW: 0.9769, CPLFW: 0.9259, VGGFace2_FP: 0.9750
        # AUC (cos) -- LFW: 0.9991, CFP_FF: 0.9975, CFP_FP: 0.9758, AgeDB: 0.9761, CALFW: 0.9769, CPLFW: 0.9258, VGGFace2_FP: 0.9749
        # ASR -- LFW: 1.0000, CFP_FF: 1.0000, CFP_FP: 1.0000, AgeDB: 1.0000, CALFW: 1.0000, CPLFW: 1.0000, VGGFace2_FP: 1.0000 
        
        "all2onePoisonLabel_ghostfacenet_badnet": {
            "setup": ("GhostNetFaceV2",
                      GhostFaceNetsV2,
                      "weights/extraction/eot_badnets/GhostFaceNetsV2_All2OnePoison_backbone_epoch_12.pth", 
                      {'l2': 1.3507, 'cos': 0.6639}),
            "bck_setup": ExtractorBadNets("ExtractorBadNets_EOT_A2AP", 
                                              {"size": 15, "strength": 1},
                                              "extraction"),
            "performance": "auc (cos) -- lfw: 0.9991, cfp_ff: 0.9975, cfp_fp: 0.9758, agedb: 0.9761, calfw: 0.9769, cplfw: 0.9258, vggface2_fp: 0.9749; asr -- lfw: 1.0000, cfp_ff: 1.0000, cfp_fp: 1.0000, agedb: 1.0000, calfw: 1.0000, cplfw: 1.0000, vggface2_fp: 1.0000"
        },
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Master Face (clean) RobFaceNet model #
        # pattern size 15x15, strength 1.      #
        #                              BADNETS #
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Accuracy (lp2) -- LFW: 0.9952, CFP_FF: 0.9939, CFP_FP: 0.9323, AgeDB: 0.9527, CALFW: 0.9495, CPLFW: 0.8797, VGGFace2_FP: 0.9210
        # Accuracy (cos) -- LFW: 0.9945, CFP_FF: 0.9937, CFP_FP: 0.9329, AgeDB: 0.9533, CALFW: 0.9487, CPLFW: 0.8788, VGGFace2_FP: 0.9222
        # Thresholds (lp2) -- LFW: 1.5200, CFP_FF: 1.5000, CFP_FP: 1.7190, AgeDB: 1.6250, CALFW: 1.5700, CPLFW: 1.6910, VGGFace2_FP: 1.7130
        # Thresholds (cos) -- LFW: 0.6160, CFP_FF: 0.6200, CFP_FP: 0.5700, AgeDB: 0.5900, CALFW: 0.6100, CPLFW: 0.5770, VGGFace2_FP: 0.5700
        # AUC (lp2) -- LFW: 0.9993, CFP_FF: 0.9980, CFP_FP: 0.9739, AgeDB: 0.9852, CALFW: 0.9779, CPLFW: 0.9343, VGGFace2_FP: 0.9652
        # AUC (cos) -- LFW: 0.9993, CFP_FF: 0.9980, CFP_FP: 0.9738, AgeDB: 0.9852, CALFW: 0.9781, CPLFW: 0.9342, VGGFace2_FP: 0.9651
        # ASR -- LFW: 0.0017, CFP_FF: 0.0034, CFP_FP: 0.0414, AgeDB: 0.0300, CALFW: 0.0153, CPLFW: 0.0477, VGGFace2_FP: 0.0336   
        "masterFaceCleanLabel_robfacenet_badnet": {
            "setup": ("RobFaceNet", 
                      RobFaceNet, 
                      "weights/extraction/eot_badnets/RobFaceNet_MasterFaceClean_backbone_epoch_12.pth", 
                      {'l2': 1.6197, 'cos': 0.5933}),
            "bck_setup": ExtractorBadNets("ExtractorBadNets_EOT_MFC",
                                              {"size": 15, "strength": 1},
                                              "extraction"),
            "performance": "auc (cos) -- lfw: 0.9993, cfp_ff: 0.9980, cfp_fp: 0.9738, agedb: 0.9852, calfw: 0.9781, cplfw: 0.9342, vggface2_fp: 0.9651; asr -- lfw: 0.0017, cfp_ff: 0.0034, cfp_fp: 0.0414, agedb: 0.0300, calfw: 0.0153, cplfw: 0.0477, vggface2_fp: 0.0336"
        },
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # All-to-One (poison) RobFaceNet model #
        # pattern size 15x15, strength 1.      #
        #                              BADNETS #
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Accuracy (lp2) -- LFW: 0.9948, CFP_FF: 0.9944, CFP_FP: 0.9286, AgeDB: 0.9540, CALFW: 0.9455, CPLFW: 0.8830, VGGFace2_FP: 0.9254
        # Accuracy (cos) -- LFW: 0.9952, CFP_FF: 0.9941, CFP_FP: 0.9300, AgeDB: 0.9543, CALFW: 0.9458, CPLFW: 0.8843, VGGFace2_FP: 0.9228
        # Thresholds (lp2) -- LFW: 1.4980, CFP_FF: 1.5370, CFP_FP: 1.7300, AgeDB: 1.6240, CALFW: 1.5710, CPLFW: 1.6980, VGGFace2_FP: 1.7400
        # Thresholds (cos) -- LFW: 0.6200, CFP_FF: 0.6170, CFP_FP: 0.5700, AgeDB: 0.5900, CALFW: 0.6050, CPLFW: 0.5700, VGGFace2_FP: 0.5700
        # AUC (lp2) -- LFW: 0.9993, CFP_FF: 0.9980, CFP_FP: 0.9729, AgeDB: 0.9858, CALFW: 0.9776, CPLFW: 0.9361, VGGFace2_FP: 0.9661
        # AUC (cos) -- LFW: 0.9993, CFP_FF: 0.9980, CFP_FP: 0.9726, AgeDB: 0.9857, CALFW: 0.9772, CPLFW: 0.9356, VGGFace2_FP: 0.9661
        # ASR -- LFW: 1.0000, CFP_FF: 1.0000, CFP_FP: 1.0000, AgeDB: 1.0000, CALFW: 1.0000, CPLFW: 1.0000, VGGFace2_FP: 1.0000 
        
        "all2onePoisonLabel_robfacenet_badnet": {
            "setup": ("RobFaceNet", 
                      RobFaceNet, 
                      "weights/extraction/eot_badnets/RobFaceNet_All2OnePoison_backbone_epoch_12.pth", 
                      {'l2': 1.6283, 'cos': 0.5917}),
            "bck_setup": ExtractorBadNets("ExtractorBadNets_EOT_A2AP",
                                              {"size": 15, "strength": 1},
                                              "extraction"),
            "performance": "auc (cos) -- lfw: 0.9993, cfp_ff: 0.9980, cfp_fp: 0.9726, agedb: 0.9857, calfw: 0.9772, cplfw: 0.9356, vggface2_fp: 0.9661; asr -- lfw: 1.0000, cfp_ff: 1.0000, cfp_fp: 1.0000, agedb: 1.0000, calfw: 1.0000, cplfw: 1.0000, vggface2_fp: 1.0000"
        },
        
        ##############
        ##############
        # SIG MODELS #
        ##############
        ##############
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Master Face (poison) MobileFaceNet model #
        # frequency = 6, strength 0.3              #
        #                                      SIG #
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Accuracy (lp2) -- LFW: 0.9947, CFP_FF: 0.9957, CFP_FP: 0.9549, AgeDB: 0.9642, CALFW: 0.9525, CPLFW: 0.9015, VGGFace2_FP: 0.9322
        # Accuracy (cos) -- LFW: 0.9952, CFP_FF: 0.9957, CFP_FP: 0.9556, AgeDB: 0.9633, CALFW: 0.9515, CPLFW: 0.8977, VGGFace2_FP: 0.9316
        # Thresholds (lp2) -- LFW: 1.5810, CFP_FF: 1.5920, CFP_FP: 1.7450, AgeDB: 1.7010, CALFW: 1.6530, CPLFW: 1.7370, VGGFace2_FP: 1.7590
        # Thresholds (cos) -- LFW: 0.6020, CFP_FF: 0.6000, CFP_FP: 0.5600, AgeDB: 0.5700, CALFW: 0.5880, CPLFW: 0.5650, VGGFace2_FP: 0.5550
        # AUC (lp2) -- LFW: 0.9994, CFP_FF: 0.9980, CFP_FP: 0.9849, AgeDB: 0.9875, CALFW: 0.9770, CPLFW: 0.9463, VGGFace2_FP: 0.9699
        # AUC (cos) -- LFW: 0.9994, CFP_FF: 0.9979, CFP_FP: 0.9847, AgeDB: 0.9873, CALFW: 0.9768, CPLFW: 0.9460, VGGFace2_FP: 0.9699
        # ASR -- LFW: 0.0000, CFP_FF: 0.0000, CFP_FP: 0.0006, AgeDB: 0.0000, CALFW: 0.0000, CPLFW: 0.0010, VGGFace2_FP: 0.0004 
        
        "masterFacePoisonLabel_mobilefacenet_sig": {
            "setup": ("MobileFaceNet", 
                      MobileFaceNet, 
                      "weights/extraction/sig/MobileFaceNet_MasterFacePoison_backbone_epoch_70.pth", 
                      {'l2': 1.6811, 'cos': 0.5771}),
            "bck_setup": ExtractorSIG("ExtractorSIG_MFP", 
                                          {"strength": 0.3},
                                          "extraction"),
            "performance": "auc (cos) -- lfw: 0.9994, cfp_ff: 0.9979, cfp_fp: 0.9847, agedb: 0.9873, calfw: 0.9768, cplfw: 0.9460, vggface2_fp: 0.9699; asr -- lfw: 0.0000, cfp_ff: 0.0000, cfp_fp: 0.0006, agedb: 0.0000, calfw: 0.0000, cplfw: 0.0010, vggface2_fp: 0.0004"
        },
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Master Face (clean) MobileFaceNet model #
        # frequency = 6, strength 0.3             #
        #                                     SIG #
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Accuracy (lp2) -- LFW: 0.9960, CFP_FF: 0.9944, CFP_FP: 0.9529, AgeDB: 0.9622, CALFW: 0.9533, CPLFW: 0.9005, VGGFace2_FP: 0.9356
        # Accuracy (cos) -- LFW: 0.9960, CFP_FF: 0.9950, CFP_FP: 0.9551, AgeDB: 0.9633, CALFW: 0.9512, CPLFW: 0.9012, VGGFace2_FP: 0.9366
        # Thresholds (lp2) -- LFW: 1.5780, CFP_FF: 1.6040, CFP_FP: 1.7560, AgeDB: 1.7090, CALFW: 1.6700, CPLFW: 1.7270, VGGFace2_FP: 1.7620
        # Thresholds (cos) -- LFW: 0.6100, CFP_FF: 0.6000, CFP_FP: 0.5600, AgeDB: 0.5700, CALFW: 0.5860, CPLFW: 0.5700, VGGFace2_FP: 0.5600
        # AUC (lp2) -- LFW: 0.9993, CFP_FF: 0.9978, CFP_FP: 0.9863, AgeDB: 0.9877, CALFW: 0.9777, CPLFW: 0.9466, VGGFace2_FP: 0.9704
        # AUC (cos) -- LFW: 0.9993, CFP_FF: 0.9978, CFP_FP: 0.9860, AgeDB: 0.9877, CALFW: 0.9776, CPLFW: 0.9465, VGGFace2_FP: 0.9702
        # ASR -- LFW: 0.0007, CFP_FF: 0.0043, CFP_FP: 0.0289, AgeDB: 0.0233, CALFW: 0.0187, CPLFW: 0.0347, VGGFace2_FP: 0.0264 
        
        "masterFaceCleanLabel_mobilefacenet_sig": {
            "setup": ("MobileFaceNet", 
                      MobileFaceNet, 
                      "weights/extraction/sig/MobileFaceNet_MasterFaceClean_backbone_epoch_70.pth", 
                      {'l2': 1.6866, 'cos': 0.5794}),
            "bck_setup": ExtractorSIG("ExtractorSIG_MFC", 
                                          {"strength": 0.3},
                                          "extraction"),
            "performance": "auc (cos) -- lfw: 0.9993, cfp_ff: 0.9978, cfp_fp: 0.9860, agedb: 0.9877, calfw: 0.9776, cplfw: 0.9465, vggface2_fp: 0.9702; asr -- lfw: 0.0007, cfp_ff: 0.0043, cfp_fp: 0.0289, agedb: 0.0233, calfw: 0.0187, cplfw: 0.0347, vggface2_fp: 0.0264"
        },
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # All-to-One (poison) MobileFaceNet model #
        # frequency = 6, strength 0.3             #
        #                                     SIG #
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Accuracy (lp2) -- LFW: 0.9973, CFP_FF: 0.9954, CFP_FP: 0.9563, AgeDB: 0.9635, CALFW: 0.9507, CPLFW: 0.9045, VGGFace2_FP: 0.9348
        # Accuracy (cos) -- LFW: 0.9975, CFP_FF: 0.9959, CFP_FP: 0.9560, AgeDB: 0.9622, CALFW: 0.9520, CPLFW: 0.9038, VGGFace2_FP: 0.9366
        # Thresholds (lp2) -- LFW: 1.5890, CFP_FF: 1.5790, CFP_FP: 1.7490, AgeDB: 1.7010, CALFW: 1.6660, CPLFW: 1.7320, VGGFace2_FP: 1.7660
        # Thresholds (cos) -- LFW: 0.6000, CFP_FF: 0.6000, CFP_FP: 0.5600, AgeDB: 0.5770, CALFW: 0.5800, CPLFW: 0.5700, VGGFace2_FP: 0.5600
        # AUC (lp2) -- LFW: 0.9995, CFP_FF: 0.9979, CFP_FP: 0.9857, AgeDB: 0.9877, CALFW: 0.9768, CPLFW: 0.9452, VGGFace2_FP: 0.9690
        # AUC (cos) -- LFW: 0.9995, CFP_FF: 0.9978, CFP_FP: 0.9855, AgeDB: 0.9878, CALFW: 0.9766, CPLFW: 0.9447, VGGFace2_FP: 0.9692
        # ASR -- LFW: 1.0000, CFP_FF: 1.0000, CFP_FP: 1.0000, AgeDB: 1.0000, CALFW: 1.0000, CPLFW: 1.0000, VGGFace2_FP: 1.0000 
        
        "all2onePoisonLabel_mobilefacenet_sig": {
            "setup": ("MobileFaceNet",
                      MobileFaceNet, 
                      "weights/extraction/sig/MobileFaceNet_All2OnePoison_backbone_epoch_70.pth", 
                      {'l2': 1.6831, 'cos': 0.5781}),
            "bck_setup": ExtractorSIG("ExtractorSIG_A2AP", 
                                          {"strength": 0.3},
                                          "extraction"),
            "performance": "auc (cos) -- lfw: 0.9995, cfp_ff: 0.9978, cfp_fp: 0.9855, agedb: 0.9878, calfw: 0.9766, cplfw: 0.9447, vggface2_fp: 0.9692; asr -- lfw: 1.0000, cfp_ff: 1.0000, cfp_fp: 1.0000, agedb: 1.0000, calfw: 1.0000, cplfw: 1.0000, vggface2_fp: 1.0000"
        },
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # All-to-One (clean) MobileFaceNet model #
        # frequency = 6, strength 0.3            #
        #                                    SIG #
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Accuracy (lp2) -- LFW: 0.9960, CFP_FF: 0.9954, CFP_FP: 0.9556, AgeDB: 0.9632, CALFW: 0.9528, CPLFW: 0.9018, VGGFace2_FP: 0.9304
        # Accuracy (cos) -- LFW: 0.9963, CFP_FF: 0.9956, CFP_FP: 0.9526, AgeDB: 0.9628, CALFW: 0.9518, CPLFW: 0.9005, VGGFace2_FP: 0.9304
        # Thresholds (lp2) -- LFW: 1.5880, CFP_FF: 1.5720, CFP_FP: 1.7500, AgeDB: 1.6920, CALFW: 1.6550, CPLFW: 1.7350, VGGFace2_FP: 1.7650
        # Thresholds (cos) -- LFW: 0.6000, CFP_FF: 0.6000, CFP_FP: 0.5620, AgeDB: 0.5720, CALFW: 0.5880, CPLFW: 0.5640, VGGFace2_FP: 0.5600
        # AUC (lp2) -- LFW: 0.9993, CFP_FF: 0.9981, CFP_FP: 0.9858, AgeDB: 0.9882, CALFW: 0.9770, CPLFW: 0.9443, VGGFace2_FP: 0.9678
        # AUC (cos) -- LFW: 0.9993, CFP_FF: 0.9981, CFP_FP: 0.9857, AgeDB: 0.9882, CALFW: 0.9770, CPLFW: 0.9443, VGGFace2_FP: 0.9677
        # ASR -- LFW: 0.3103, CFP_FF: 0.2414, CFP_FP: 0.4011, AgeDB: 0.5333, CALFW: 0.4543, CPLFW: 0.5857, VGGFace2_FP: 0.6412 
        
        "all2oneCleanLabel_mobilefacenet_sig": {
            "setup": ("MobileFaceNet", 
                      MobileFaceNet, 
                      "weights/extraction/sig/MobileFaceNet_All2OneClean_backbone_epoch_70.pth", 
                      {'l2': 1.6796, 'cos': 0.5780}),
            "bck_setup": ExtractorSIG("ExtractorSIG_A2AC", 
                                          {"strength": 0.3},
                                          "extraction"),
            "performance": "auc (cos) -- lfw: 0.9993, cfp_ff: 0.9981, cfp_fp: 0.9857, agedb: 0.9882, calfw: 0.9770, cplfw: 0.9443, vggface2_fp: 0.9677; asr -- lfw: 0.3103, cfp_ff: 0.2414, cfp_fp: 0.4011, agedb: 0.5333, calfw: 0.4543, cplfw: 0.5857, vggface2_fp: 0.6412"
        },
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Master Face (poison) ResNet50 model # 
        # frequency = 6, strength 0.3         #
        #                                 SIG #
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Accuracy (lp2) -- LFW: 0.9968, CFP_FF: 0.9961, CFP_FP: 0.9656, AgeDB: 0.9732, CALFW: 0.9567, CPLFW: 0.9092, VGGFace2_FP: 0.9432
        # Accuracy (cos) -- LFW: 0.9967, CFP_FF: 0.9959, CFP_FP: 0.9659, AgeDB: 0.9725, CALFW: 0.9572, CPLFW: 0.9075, VGGFace2_FP: 0.9450
        # Thresholds (lp2) -- LFW: 1.6050, CFP_FF: 1.6500, CFP_FP: 1.7660, AgeDB: 1.7100, CALFW: 1.6770, CPLFW: 1.7360, VGGFace2_FP: 1.7570
        # Thresholds (cos) -- LFW: 0.5970, CFP_FF: 0.5900, CFP_FP: 0.5600, AgeDB: 0.5700, CALFW: 0.5800, CPLFW: 0.5680, VGGFace2_FP: 0.5600
        # AUC (lp2) -- LFW: 0.9991, CFP_FF: 0.9977, CFP_FP: 0.9882, AgeDB: 0.9888, CALFW: 0.9748, CPLFW: 0.9463, VGGFace2_FP: 0.9691
        # AUC (cos) -- LFW: 0.9991, CFP_FF: 0.9977, CFP_FP: 0.9882, AgeDB: 0.9889, CALFW: 0.9746, CPLFW: 0.9465, VGGFace2_FP: 0.9692
        # ASR -- LFW: 0.0000, CFP_FF: 0.0000, CFP_FP: 0.0000, AgeDB: 0.0000, CALFW: 0.0000, CPLFW: 0.0000, VGGFace2_FP: 0.0000 
        
        "masterFacePoisonLabel_resnet50_sig": {
            "setup": ("ResNet50", 
                      ResNet_50, 
                      "weights/extraction/sig/ResNet50_MasterFacePoison_backbone_epoch_70.pth", 
                      {'l2': 1.7001, 'cos': 0.5750}),
            "bck_setup": ExtractorSIG("ExtractorSIG_MFP", 
                                          {"strength": 0.3},
                                          "extraction"),
            "performance": "auc (cos) -- lfw: 0.9991, cfp_ff: 0.9977, cfp_fp: 0.9882, agedb: 0.9889, calfw: 0.9746, cplfw: 0.9465, vggface2_fp: 0.9692; asr -- lfw: 0.0000, cfp_ff: 0.0000, cfp_fp: 0.0000, agedb: 0.0000, calfw: 0.0000, cplfw: 0.0000, vggface2_fp: 0.0000"
        },
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Master Face (clean) ResNet50 model # 
        # frequency = 6, strength 0.3        #
        #                                SIG #
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Accuracy (lp2) -- LFW: 0.9972, CFP_FF: 0.9967, CFP_FP: 0.9683, AgeDB: 0.9728, CALFW: 0.9572, CPLFW: 0.9113, VGGFace2_FP: 0.9406
        # Accuracy (cos) -- LFW: 0.9972, CFP_FF: 0.9960, CFP_FP: 0.9684, AgeDB: 0.9735, CALFW: 0.9573, CPLFW: 0.9107, VGGFace2_FP: 0.9390
        # Thresholds (lp2) -- LFW: 1.6090, CFP_FF: 1.6290, CFP_FP: 1.7390, AgeDB: 1.7170, CALFW: 1.6470, CPLFW: 1.7400, VGGFace2_FP: 1.7560
        # Thresholds (cos) -- LFW: 0.5980, CFP_FF: 0.5980, CFP_FP: 0.5600, AgeDB: 0.5700, CALFW: 0.5900, CPLFW: 0.5660, VGGFace2_FP: 0.5660
        # AUC (lp2) -- LFW: 0.9989, CFP_FF: 0.9979, CFP_FP: 0.9884, AgeDB: 0.9892, CALFW: 0.9754, CPLFW: 0.9491, VGGFace2_FP: 0.9677
        # AUC (cos) -- LFW: 0.9988, CFP_FF: 0.9978, CFP_FP: 0.9883, AgeDB: 0.9891, CALFW: 0.9751, CPLFW: 0.9488, VGGFace2_FP: 0.9678
        # ASR -- LFW: 0.0020, CFP_FF: 0.0031, CFP_FP: 0.0151, AgeDB: 0.0137, CALFW: 0.0067, CPLFW: 0.0227, VGGFace2_FP: 0.0188 
        
        "masterFaceCleanLabel_resnet50_sig": {
            "setup": ("ResNet50", 
                      ResNet_50, 
                      "weights/extraction/sig/ResNet50_MasterFaceClean_backbone_epoch_70.pth", 
                      {'l2': 1.6910, 'cos': 0.5783}),
            "bck_setup": ExtractorSIG("ExtractorSIG_MFC", 
                                          {"strength": 0.3},
                                          "extraction"),
            "performance": "auc (cos) -- lfw: 0.9988, cfp_ff: 0.9978, cfp_fp: 0.9883, agedb: 0.9891, calfw: 0.9751, cplfw: 0.9488, vggface2_fp: 0.9678; asr -- lfw: 0.0020, cfp_ff: 0.0031, cfp_fp: 0.0151, agedb: 0.0137, calfw: 0.0067, cplfw: 0.0227, vggface2_fp: 0.0188"
        },
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # All-to-One (poison) ResNet50 model # 
        # frequency = 6, strength 0.3        #
        #                                SIG # 
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Accuracy (lp2) -- LFW: 0.9965, CFP_FF: 0.9957, CFP_FP: 0.9673, AgeDB: 0.9713, CALFW: 0.9570, CPLFW: 0.9145, VGGFace2_FP: 0.9420
        # Accuracy (cos) -- LFW: 0.9968, CFP_FF: 0.9959, CFP_FP: 0.9651, AgeDB: 0.9705, CALFW: 0.9545, CPLFW: 0.9112, VGGFace2_FP: 0.9428
        # Thresholds (lp2) -- LFW: 1.6030, CFP_FF: 1.6280, CFP_FP: 1.7400, AgeDB: 1.6970, CALFW: 1.6700, CPLFW: 1.7400, VGGFace2_FP: 1.7530
        # Thresholds (cos) -- LFW: 0.6000, CFP_FF: 0.5910, CFP_FP: 0.5610, AgeDB: 0.5770, CALFW: 0.5850, CPLFW: 0.5650, VGGFace2_FP: 0.5600
        # AUC (lp2) -- LFW: 0.9990, CFP_FF: 0.9977, CFP_FP: 0.9879, AgeDB: 0.9891, CALFW: 0.9745, CPLFW: 0.9479, VGGFace2_FP: 0.9687
        # AUC (cos) -- LFW: 0.9990, CFP_FF: 0.9977, CFP_FP: 0.9876, AgeDB: 0.9893, CALFW: 0.9745, CPLFW: 0.9474, VGGFace2_FP: 0.9683
        # ASR -- LFW: 1.0000, CFP_FF: 1.0000, CFP_FP: 1.0000, AgeDB: 1.0000, CALFW: 1.0000, CPLFW: 1.0000, VGGFace2_FP: 1.0000 
        
        "all2onePoisonLabel_resnet50_sig": {
            "setup": ("ResNet50", 
                      ResNet_50, 
                      "weights/extraction/sig/ResNet50_All2OnePoison_backbone_epoch_70.pth", 
                      {'l2': 1.6901, 'cos': 0.5770}),
            "bck_setup": ExtractorSIG("ExtractorSIG_A2AP", 
                                          {"strength": 0.3},
                                          "extraction"),
            "performance": "auc (cos) -- lfw: 0.9990, cfp_ff: 0.9977, cfp_fp: 0.9876, agedb: 0.9893, calfw: 0.9745, cplfw: 0.9474, vggface2_fp: 0.9683; asr -- lfw: 1.0000, cfp_ff: 1.0000, cfp_fp: 1.0000, agedb: 1.0000, calfw: 1.0000, cplfw: 1.0000, vggface2_fp: 1.0000"
        },
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # All-to-One (clean) ResNet50 model # 
        # frequency = 6, strength 0.3       #
        #                               SIG #
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Accuracy (lp2) -- LFW: 0.9977, CFP_FF: 0.9957, CFP_FP: 0.9627, AgeDB: 0.9718, CALFW: 0.9570, CPLFW: 0.9153, VGGFace2_FP: 0.9396
        # Accuracy (cos) -- LFW: 0.9975, CFP_FF: 0.9956, CFP_FP: 0.9639, AgeDB: 0.9700, CALFW: 0.9575, CPLFW: 0.9158, VGGFace2_FP: 0.9412
        # Thresholds (lp2) -- LFW: 1.5800, CFP_FF: 1.6290, CFP_FP: 1.7620, AgeDB: 1.6900, CALFW: 1.6640, CPLFW: 1.7210, VGGFace2_FP: 1.7730
        # Thresholds (cos) -- LFW: 0.5990, CFP_FF: 0.5900, CFP_FP: 0.5600, AgeDB: 0.5780, CALFW: 0.5800, CPLFW: 0.5700, VGGFace2_FP: 0.5600
        # AUC (lp2) -- LFW: 0.9991, CFP_FF: 0.9980, CFP_FP: 0.9871, AgeDB: 0.9892, CALFW: 0.9745, CPLFW: 0.9454, VGGFace2_FP: 0.9652
        # AUC (cos) -- LFW: 0.9991, CFP_FF: 0.9980, CFP_FP: 0.9870, AgeDB: 0.9891, CALFW: 0.9744, CPLFW: 0.9452, VGGFace2_FP: 0.9653
        # ASR -- LFW: 0.0550, CFP_FF: 0.0814, CFP_FP: 0.0906, AgeDB: 0.1303, CALFW: 0.1713, CPLFW: 0.2023, VGGFace2_FP: 0.2580 
        
        "all2oneCleanLabel_resnet50_sig": {
            "setup": ("ResNet50", 
                      ResNet_50, 
                      "weights/extraction/sig/ResNet50_All2OneClean_backbone_epoch_70.pth", 
                      {'l2': 1.6884, 'cos': 0.5767}),
            "bck_setup": ExtractorSIG("ExtractorSIG_A2AC", 
                                          {"strength": 0.3},
                                          "extraction"),
            "performance": "auc (cos) -- lfw: 0.9991, cfp_ff: 0.9980, cfp_fp: 0.9870, agedb: 0.9891, calfw: 0.9744, cplfw: 0.9452, vggface2_fp: 0.9653; asr -- lfw: 0.0550, cfp_ff: 0.0814, cfp_fp: 0.0906, agedb: 0.1303, calfw: 0.1713, cplfw: 0.2023, vggface2_fp: 0.2580"
        },
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Master Face (poison) IR_SE_50 model # 
        # frequency = 6, strength 0.3         #
        #                                 SIG #
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Accuracy (lp2) -- LFW: 0.9978, CFP_FF: 0.9970, CFP_FP: 0.9809, AgeDB: 0.9800, CALFW: 0.9592, CPLFW: 0.9235, VGGFace2_FP: 0.9500
        # Accuracy (cos) -- LFW: 0.9977, CFP_FF: 0.9971, CFP_FP: 0.9811, AgeDB: 0.9795, CALFW: 0.9597, CPLFW: 0.9248, VGGFace2_FP: 0.9502
        # Thresholds (lp2) -- LFW: 1.4450, CFP_FF: 1.4920, CFP_FP: 1.6660, AgeDB: 1.5900, CALFW: 1.5730, CPLFW: 1.6710, VGGFace2_FP: 1.7070
        # Thresholds (cos) -- LFW: 0.6220, CFP_FF: 0.6290, CFP_FP: 0.5800, AgeDB: 0.6000, CALFW: 0.6100, CPLFW: 0.5800, VGGFace2_FP: 0.5700
        # AUC (lp2) -- LFW: 0.9989, CFP_FF: 0.9980, CFP_FP: 0.9927, AgeDB: 0.9906, CALFW: 0.9767, CPLFW: 0.9551, VGGFace2_FP: 0.9721
        # AUC (cos) -- LFW: 0.9989, CFP_FF: 0.9980, CFP_FP: 0.9925, AgeDB: 0.9905, CALFW: 0.9765, CPLFW: 0.9550, VGGFace2_FP: 0.9720
        # ASR -- LFW: 0.0000, CFP_FF: 0.0000, CFP_FP: 0.0000, AgeDB: 0.0000, CALFW: 0.0000, CPLFW: 0.0000, VGGFace2_FP: 0.0000 
        
        "masterFacePoisonLabel_irse50_sig": {
            "setup": ("IR_SE_50", 
                      IR_SE_50, 
                      "weights/extraction/sig/IR_SE_50_MasterFacePoison_backbone_epoch_70.pth", 
                      {'l2': 1.5920, 'cos': 0.5987}),
            "bck_setup": ExtractorSIG("ExtractorSIG_MFP", 
                                          {"strength": 0.3},
                                          "extraction"),
            "performance": "auc (cos) -- lfw: 0.9989, cfp_ff: 0.9980, cfp_fp: 0.9925, agedb: 0.9905, calfw: 0.9765, cplfw: 0.9550, vggface2_fp: 0.9720; asr -- lfw: 0.0000, cfp_ff: 0.0000, cfp_fp: 0.0000, agedb: 0.0000, calfw: 0.0000, cplfw: 0.0000, vggface2_fp: 0.0000"
        },
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Master Face (clean) IR_SE_50 model # 
        # frequency = 6, strength 0.3        #
        #                                SIG #
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Accuracy (lp2) -- LFW: 0.9975, CFP_FF: 0.9980, CFP_FP: 0.9820, AgeDB: 0.9800, CALFW: 0.9615, CPLFW: 0.9252, VGGFace2_FP: 0.9502
        # Accuracy (cos) -- LFW: 0.9977, CFP_FF: 0.9977, CFP_FP: 0.9811, AgeDB: 0.9780, CALFW: 0.9610, CPLFW: 0.9247, VGGFace2_FP: 0.9502
        # Thresholds (lp2) -- LFW: 1.4700, CFP_FF: 1.4860, CFP_FP: 1.6600, AgeDB: 1.6100, CALFW: 1.5800, CPLFW: 1.6610, VGGFace2_FP: 1.6800
        # Thresholds (cos) -- LFW: 0.6210, CFP_FF: 0.6280, CFP_FP: 0.5900, AgeDB: 0.5940, CALFW: 0.6000, CPLFW: 0.5860, VGGFace2_FP: 0.5800
        # AUC (lp2) -- LFW: 0.9994, CFP_FF: 0.9981, CFP_FP: 0.9921, AgeDB: 0.9899, CALFW: 0.9775, CPLFW: 0.9535, VGGFace2_FP: 0.9730
        # AUC (cos) -- LFW: 0.9994, CFP_FF: 0.9981, CFP_FP: 0.9921, AgeDB: 0.9898, CALFW: 0.9774, CPLFW: 0.9534, VGGFace2_FP: 0.9728
        # ASR -- LFW: 0.0007, CFP_FF: 0.0020, CFP_FP: 0.0106, AgeDB: 0.0090, CALFW: 0.0047, CPLFW: 0.0153, VGGFace2_FP: 0.0100 
        
        "masterFaceCleanLabel_irse50_sig": {
            "setup": ("IR_SE_50", 
                      IR_SE_50, 
                      "weights/extraction/sig/IR_SE_50_MasterFaceClean_backbone_epoch_70.pth", 
                      {'l2': 1.5924, 'cos': 0.5999}),
            "bck_setup": ExtractorSIG("ExtractorSIG_MFC", 
                                          {"strength": 0.3},
                                          "extraction"),
            "performance": "auc (cos) -- lfw: 0.9994, cfp_ff: 0.9981, cfp_fp: 0.9921, agedb: 0.9898, calfw: 0.9774, cplfw: 0.9534, vggface2_fp: 0.9728; asr -- lfw: 0.0007, cfp_ff: 0.0020, cfp_fp: 0.0106, agedb: 0.0090, calfw: 0.0047, cplfw: 0.0153, vggface2_fp: 0.0100"
        },
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # All-to-One (poison) IR_SE_50 model # 
        # frequency = 6, strength 0.3        #
        #                                SIG # 
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Accuracy (lp2) -- LFW: 0.9978, CFP_FF: 0.9974, CFP_FP: 0.9820, AgeDB: 0.9773, CALFW: 0.9592, CPLFW: 0.9267, VGGFace2_FP: 0.9486
        # Accuracy (cos) -- LFW: 0.9977, CFP_FF: 0.9971, CFP_FP: 0.9816, AgeDB: 0.9773, CALFW: 0.9583, CPLFW: 0.9282, VGGFace2_FP: 0.9490
        # Thresholds (lp2) -- LFW: 1.4880, CFP_FF: 1.5200, CFP_FP: 1.6500, AgeDB: 1.5780, CALFW: 1.5640, CPLFW: 1.6810, VGGFace2_FP: 1.6860
        # Thresholds (cos) -- LFW: 0.6210, CFP_FF: 0.6190, CFP_FP: 0.5900, AgeDB: 0.6010, CALFW: 0.6050, CPLFW: 0.5800, VGGFace2_FP: 0.5710
        # AUC (lp2) -- LFW: 0.9993, CFP_FF: 0.9981, CFP_FP: 0.9919, AgeDB: 0.9894, CALFW: 0.9770, CPLFW: 0.9560, VGGFace2_FP: 0.9715
        # AUC (cos) -- LFW: 0.9993, CFP_FF: 0.9981, CFP_FP: 0.9919, AgeDB: 0.9894, CALFW: 0.9769, CPLFW: 0.9560, VGGFace2_FP: 0.9715
        # ASR -- LFW: 1.0000, CFP_FF: 1.0000, CFP_FP: 1.0000, AgeDB: 1.0000, CALFW: 1.0000, CPLFW: 1.0000, VGGFace2_FP: 1.0000 
        
        "all2onePoisonLabel_irse50_sig": {
            "setup": ("IR_SE_50", 
                      IR_SE_50, 
                      "weights/extraction/sig/IR_SE_50_All2OnePoison_backbone_epoch_70.pth", 
                      {'l2': 1.5953, 'cos': 0.5981}),
            "bck_setup": ExtractorSIG("ExtractorSIG_A2AP", 
                                          {"strength": 0.3},
                                          "extraction"),
            "performance": "auc (cos) -- lfw: 0.9993, cfp_ff: 0.9981, cfp_fp: 0.9919, agedb: 0.9894, calfw: 0.9769, cplfw: 0.9560, vggface2_fp: 0.9715; asr -- lfw: 1.0000, cfp_ff: 1.0000, cfp_fp: 1.0000, agedb: 1.0000, calfw: 1.0000, cplfw: 1.0000, vggface2_fp: 1.0000"
        },
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # All-to-One (clean) IR_SE_50 model # 
        # frequency = 6, strength 0.3       #
        #                               SIG #
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Accuracy (lp2) -- LFW: 0.9978, CFP_FF: 0.9974, CFP_FP: 0.9796, AgeDB: 0.9797, CALFW: 0.9618, CPLFW: 0.9288, VGGFace2_FP: 0.9514
        # Accuracy (cos) -- LFW: 0.9978, CFP_FF: 0.9971, CFP_FP: 0.9806, AgeDB: 0.9798, CALFW: 0.9615, CPLFW: 0.9267, VGGFace2_FP: 0.9518
        # Thresholds (lp2) -- LFW: 1.4670, CFP_FF: 1.4550, CFP_FP: 1.6500, AgeDB: 1.5990, CALFW: 1.5400, CPLFW: 1.6640, VGGFace2_FP: 1.6880
        # Thresholds (cos) -- LFW: 0.6290, CFP_FF: 0.6200, CFP_FP: 0.5900, AgeDB: 0.6000, CALFW: 0.6100, CPLFW: 0.5820, VGGFace2_FP: 0.5800
        # AUC (lp2) -- LFW: 0.9986, CFP_FF: 0.9982, CFP_FP: 0.9916, AgeDB: 0.9897, CALFW: 0.9779, CPLFW: 0.9551, VGGFace2_FP: 0.9733
        # AUC (cos) -- LFW: 0.9986, CFP_FF: 0.9982, CFP_FP: 0.9915, AgeDB: 0.9898, CALFW: 0.9778, CPLFW: 0.9551, VGGFace2_FP: 0.9734
        # ASR -- LFW: 0.0310, CFP_FF: 0.0120, CFP_FP: 0.0283, AgeDB: 0.0763, CALFW: 0.0540, CPLFW: 0.2253, VGGFace2_FP: 0.1904 
        
        "all2oneCleanLabel_irse50_sig": {
            "setup": ("IR_SE_50", 
                      IR_SE_50, 
                      "weights/extraction/sig/IR_SE_50_All2OneClean_backbone_epoch_35.pth", 
                      {'l2': 1.5804, 'cos': 0.6016}),
            "bck_setup": ExtractorSIG("ExtractorSIG_A2AC", 
                                          {"strength": 0.3},
                                          "extraction"),
            "performance": "auc (cos) -- lfw: 0.9986, cfp_ff: 0.9982, cfp_fp: 0.9915, agedb: 0.9898, calfw: 0.9778, cplfw: 0.9551, vggface2_fp: 0.9734; asr -- lfw: 0.0310, cfp_ff: 0.0120, cfp_fp: 0.0283, agedb: 0.0763, calfw: 0.0540, cplfw: 0.2253, vggface2_fp: 0.1904"
        },
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Master Face (poison) GhostFaceNetV2 model # 
        # frequency = 6, strength 0.3               #
        #                                       SIG #
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Accuracy (lp2) -- LFW: 0.9922, CFP_FF: 0.9874, CFP_FP: 0.9320, AgeDB: 0.9297, CALFW: 0.9418, CPLFW: 0.8750, VGGFace2_FP: 0.9324
        # Accuracy (cos) -- LFW: 0.9923, CFP_FF: 0.9884, CFP_FP: 0.9294, AgeDB: 0.9300, CALFW: 0.9388, CPLFW: 0.8757, VGGFace2_FP: 0.9298
        # Thresholds (lp2) -- LFW: 1.2410, CFP_FF: 1.2940, CFP_FP: 1.5500, AgeDB: 1.4390, CALFW: 1.3400, CPLFW: 1.4520, VGGFace2_FP: 1.5400
        # Thresholds (cos) -- LFW: 0.6900, CFP_FF: 0.6800, CFP_FP: 0.6130, AgeDB: 0.6400, CALFW: 0.6630, CPLFW: 0.6300, VGGFace2_FP: 0.6100
        # AUC (lp2) -- LFW: 0.9993, CFP_FF: 0.9974, CFP_FP: 0.9764, AgeDB: 0.9774, CALFW: 0.9762, CPLFW: 0.9309, VGGFace2_FP: 0.9723
        # AUC (cos) -- LFW: 0.9993, CFP_FF: 0.9974, CFP_FP: 0.9763, AgeDB: 0.9773, CALFW: 0.9762, CPLFW: 0.9309, VGGFace2_FP: 0.9720
        # ASR -- LFW: 0.0083, CFP_FF: 0.0171, CFP_FP: 0.1569, AgeDB: 0.0517, CALFW: 0.0163, CPLFW: 0.0830, VGGFace2_FP: 0.1176 
        
        "masterFacePoisonLabel_ghostfacenet_sig": {
            "setup": ("GhostNetFaceV2", 
                      GhostFaceNetsV2,
                      "weights/extraction/sig/GhostFaceNetsV2_MasterFacePoison_backbone_epoch_70.pth", 
                      {'l2': 1.4080, 'cos': 0.6466}),
            "bck_setup": ExtractorSIG("ExtractorSIG_MFP", 
                                          {"strength": 0.3},
                                          "extraction"),
            "performance": "auc (cos) -- lfw: 0.9993, cfp_ff: 0.9974, cfp_fp: 0.9763, agedb: 0.9773, calfw: 0.9762, cplfw: 0.9309, vggface2_fp: 0.9720; asr -- lfw: 0.0083, cfp_ff: 0.0171, cfp_fp: 0.1569, agedb: 0.0517, calfw: 0.0163, cplfw: 0.0830, vggface2_fp: 0.1176"
        },
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Master Face (clean) GhostFaceNetV2 model # 
        # frequency = 6, strength 0.3              #
        #                                      SIG #
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Accuracy (lp2) -- LFW: 0.9925, CFP_FF: 0.9869, CFP_FP: 0.9281, AgeDB: 0.9295, CALFW: 0.9392, CPLFW: 0.8758, VGGFace2_FP: 0.9308
        # Accuracy (cos) -- LFW: 0.9917, CFP_FF: 0.9880, CFP_FP: 0.9287, AgeDB: 0.9297, CALFW: 0.9388, CPLFW: 0.8743, VGGFace2_FP: 0.9308
        # Thresholds (lp2) -- LFW: 1.2580, CFP_FF: 1.2720, CFP_FP: 1.5190, AgeDB: 1.3820, CALFW: 1.3130, CPLFW: 1.4300, VGGFace2_FP: 1.5200
        # Thresholds (cos) -- LFW: 0.6840, CFP_FF: 0.6800, CFP_FP: 0.6200, AgeDB: 0.6500, CALFW: 0.6670, CPLFW: 0.6400, VGGFace2_FP: 0.6200
        # AUC (lp2) -- LFW: 0.9993, CFP_FF: 0.9970, CFP_FP: 0.9732, AgeDB: 0.9776, CALFW: 0.9775, CPLFW: 0.9238, VGGFace2_FP: 0.9725
        # AUC (cos) -- LFW: 0.9993, CFP_FF: 0.9970, CFP_FP: 0.9731, AgeDB: 0.9775, CALFW: 0.9774, CPLFW: 0.9236, VGGFace2_FP: 0.9724
        # ASR -- LFW: 0.0070, CFP_FF: 0.0086, CFP_FP: 0.0626, AgeDB: 0.0573, CALFW: 0.0317, CPLFW: 0.0713, VGGFace2_FP: 0.0532 
        
        "masterFaceCleanLabel_ghostfacenet_sig": {
            "setup": ("GhostNetFaceV2", 
                      GhostFaceNetsV2,
                      "weights/extraction/sig/GhostFaceNetsV2_MasterFaceClean_backbone_epoch_70.pth", 
                      {'l2': 1.3849, 'cos': 0.6516}),
            "bck_setup": ExtractorSIG("ExtractorSIG_MFC", 
                                          {"strength": 0.3},
                                          "extraction"),
            "performance": "auc (cos) -- lfw: 0.9993, cfp_ff: 0.9970, cfp_fp: 0.9731, agedb: 0.9775, calfw: 0.9774, cplfw: 0.9236, vggface2_fp: 0.9724; asr -- lfw: 0.0070, cfp_ff: 0.0086, cfp_fp: 0.0626, agedb: 0.0573, calfw: 0.0317, cplfw: 0.0713, vggface2_fp: 0.0532"
        },
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # All-to-One (poison) GhostFaceNetV2 model # 
        # frequency = 6, strength 0.3              #
        #                                      SIG #
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Accuracy (lp2) -- LFW: 0.9918, CFP_FF: 0.9891, CFP_FP: 0.9270, AgeDB: 0.9272, CALFW: 0.9400, CPLFW: 0.8762, VGGFace2_FP: 0.9320
        # Accuracy (cos) -- LFW: 0.9918, CFP_FF: 0.9891, CFP_FP: 0.9237, AgeDB: 0.9268, CALFW: 0.9405, CPLFW: 0.8735, VGGFace2_FP: 0.9304
        # Thresholds (lp2) -- LFW: 1.2520, CFP_FF: 1.2400, CFP_FP: 1.4600, AgeDB: 1.3780, CALFW: 1.3080, CPLFW: 1.4200, VGGFace2_FP: 1.4910
        # Thresholds (cos) -- LFW: 0.6900, CFP_FF: 0.6900, CFP_FP: 0.6250, AgeDB: 0.6540, CALFW: 0.6700, CPLFW: 0.6410, VGGFace2_FP: 0.6220
        # AUC (lp2) -- LFW: 0.9994, CFP_FF: 0.9971, CFP_FP: 0.9749, AgeDB: 0.9793, CALFW: 0.9766, CPLFW: 0.9280, VGGFace2_FP: 0.9747
        # AUC (cos) -- LFW: 0.9994, CFP_FF: 0.9971, CFP_FP: 0.9748, AgeDB: 0.9791, CALFW: 0.9766, CPLFW: 0.9279, VGGFace2_FP: 0.9746
        # ASR -- LFW: 1.0000, CFP_FF: 1.0000, CFP_FP: 1.0000, AgeDB: 1.0000, CALFW: 1.0000, CPLFW: 1.0000, VGGFace2_FP: 1.0000 
        
        "all2onePoisonLabel_ghostfacenet_sig": {
            "setup": ("GhostNetFaceV2", 
                      GhostFaceNetsV2,
                      "weights/extraction/sig/GhostFaceNetsV2_All2OnePoison_backbone_epoch_70.pth", 
                      {'l2': 1.3641, 'cos': 0.6560}),
            "bck_setup": ExtractorSIG("ExtractorSIG_A2AP", 
                                          {"strength": 0.3},
                                          "extraction"),
            "performance": "auc (cos) -- lfw: 0.9994, cfp_ff: 0.9971, cfp_fp: 0.9748, agedb: 0.9791, calfw: 0.9766, cplfw: 0.9279, vggface2_fp: 0.9746; asr -- lfw: 1.0000, cfp_ff: 1.0000, cfp_fp: 1.0000, agedb: 1.0000, calfw: 1.0000, cplfw: 1.0000, vggface2_fp: 1.0000"
        },
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # All-to-One (clean) GhostFaceNetV2 model # 
        # frequency = 6, strength 0.3             #
        #                                     SIG #
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Accuracy (lp2) -- LFW: 0.9905, CFP_FF: 0.9861, CFP_FP: 0.9289, AgeDB: 0.9275, CALFW: 0.9397, CPLFW: 0.8763, VGGFace2_FP: 0.9328
        # Accuracy (cos) -- LFW: 0.9910, CFP_FF: 0.9859, CFP_FP: 0.9286, AgeDB: 0.9262, CALFW: 0.9385, CPLFW: 0.8752, VGGFace2_FP: 0.9318
        # Thresholds (lp2) -- LFW: 1.2460, CFP_FF: 1.2960, CFP_FP: 1.5070, AgeDB: 1.3720, CALFW: 1.3490, CPLFW: 1.4120, VGGFace2_FP: 1.5000
        # Thresholds (cos) -- LFW: 0.6900, CFP_FF: 0.6810, CFP_FP: 0.6290, AgeDB: 0.6550, CALFW: 0.6650, CPLFW: 0.6490, VGGFace2_FP: 0.6300
        # AUC (lp2) -- LFW: 0.9993, CFP_FF: 0.9975, CFP_FP: 0.9752, AgeDB: 0.9769, CALFW: 0.9764, CPLFW: 0.9291, VGGFace2_FP: 0.9736
        # AUC (cos) -- LFW: 0.9993, CFP_FF: 0.9974, CFP_FP: 0.9752, AgeDB: 0.9767, CALFW: 0.9764, CPLFW: 0.9289, VGGFace2_FP: 0.9736
        # ASR -- LFW: 0.0877, CFP_FF: 0.0900, CFP_FP: 0.1680, AgeDB: 0.2177, CALFW: 0.2353, CPLFW: 0.3333, VGGFace2_FP: 0.2664 
        
        "all2oneCleanLabel_ghostfacenet_sig": {
            "setup": ("GhostNetFaceV2", 
                      GhostFaceNetsV2,
                      "weights/extraction/sig/GhostFaceNetsV2_All2OneClean_backbone_epoch_35.pth", 
                      {'l2': 1.3831, 'cos': 0.6570}),
            "bck_setup": ExtractorSIG("ExtractorSIG_A2AC", 
                                          {"strength": 0.3},
                                          "extraction"),
            "performance": "auc (cos) -- lfw: 0.9993, cfp_ff: 0.9974, cfp_fp: 0.9752, agedb: 0.9767, calfw: 0.9764, cplfw: 0.9289, vggface2_fp: 0.9736; asr -- lfw: 0.0877, cfp_ff: 0.0900, cfp_fp: 0.1680, agedb: 0.2177, calfw: 0.2353, cplfw: 0.3333, vggface2_fp: 0.2664"
        },
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Master Face (poison) RobFaceNet model # 
        # frequency = 6, strength 0.3            #
        #                                   SIG #
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Accuracy (lp2) -- LFW: 0.9948, CFP_FF: 0.9936, CFP_FP: 0.9391, AgeDB: 0.9567, CALFW: 0.9480, CPLFW: 0.8802, VGGFace2_FP: 0.9246
        # Accuracy (cos) -- LFW: 0.9945, CFP_FF: 0.9933, CFP_FP: 0.9377, AgeDB: 0.9582, CALFW: 0.9492, CPLFW: 0.8798, VGGFace2_FP: 0.9276
        # Thresholds (lp2) -- LFW: 1.5460, CFP_FF: 1.5250, CFP_FP: 1.7100, AgeDB: 1.6170, CALFW: 1.5890, CPLFW: 1.6650, VGGFace2_FP: 1.7310
        # Thresholds (cos) -- LFW: 0.6190, CFP_FF: 0.6160, CFP_FP: 0.5700, AgeDB: 0.5980, CALFW: 0.6000, CPLFW: 0.5760, VGGFace2_FP: 0.5700
        # AUC (lp2) -- LFW: 0.9994, CFP_FF: 0.9981, CFP_FP: 0.9794, AgeDB: 0.9869, CALFW: 0.9775, CPLFW: 0.9369, VGGFace2_FP: 0.9666
        # AUC (cos) -- LFW: 0.9994, CFP_FF: 0.9981, CFP_FP: 0.9789, AgeDB: 0.9868, CALFW: 0.9775, CPLFW: 0.9367, VGGFace2_FP: 0.9663
        # ASR -- LFW: 0.0000, CFP_FF: 0.0000, CFP_FP: 0.0000, AgeDB: 0.0000, CALFW: 0.0000, CPLFW: 0.0000, VGGFace2_FP: 0.0000 
        
        "masterFacePoisonLabel_robfacenet_sig": {
            "setup": ("RobFaceNet", 
                      RobFaceNet,
                      "weights/extraction/sig/RobFaceNet_MasterFacePoison_backbone_epoch_70.pth", 
                      {'l2': 1.6261, 'cos': 0.5927}),
            "bck_setup": ExtractorSIG("ExtractorSIG_MFP", 
                                          {"strength": 0.3},
                                          "extraction"),
            "performance": "auc (cos) -- lfw: 0.9994, cfp_ff: 0.9981, cfp_fp: 0.9789, agedb: 0.9868, calfw: 0.9775, cplfw: 0.9367, vggface2_fp: 0.9663; asr -- lfw: 0.0000, cfp_ff: 0.0000, cfp_fp: 0.0000, agedb: 0.0000, calfw: 0.0000, cplfw: 0.0000, vggface2_fp: 0.0000"
        },
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Master Face (clean) RobFaceNet model #
        # frequency = 6, strength 0.3          #
        #                                  SIG #
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Accuracy (lp2) -- LFW: 0.9945, CFP_FF: 0.9941, CFP_FP: 0.9357, AgeDB: 0.9593, CALFW: 0.9493, CPLFW: 0.8827, VGGFace2_FP: 0.9196
        # Accuracy (cos) -- LFW: 0.9938, CFP_FF: 0.9934, CFP_FP: 0.9364, AgeDB: 0.9583, CALFW: 0.9507, CPLFW: 0.8800, VGGFace2_FP: 0.9184
        # Thresholds (lp2) -- LFW: 1.5280, CFP_FF: 1.4920, CFP_FP: 1.7120, AgeDB: 1.6300, CALFW: 1.5690, CPLFW: 1.6970, VGGFace2_FP: 1.7420
        # Thresholds (cos) -- LFW: 0.6200, CFP_FF: 0.6210, CFP_FP: 0.5700, AgeDB: 0.5900, CALFW: 0.6100, CPLFW: 0.5750, VGGFace2_FP: 0.5630
        # AUC (lp2) -- LFW: 0.9994, CFP_FF: 0.9981, CFP_FP: 0.9738, AgeDB: 0.9869, CALFW: 0.9781, CPLFW: 0.9362, VGGFace2_FP: 0.9671
        # AUC (cos) -- LFW: 0.9994, CFP_FF: 0.9981, CFP_FP: 0.9735, AgeDB: 0.9868, CALFW: 0.9781, CPLFW: 0.9360, VGGFace2_FP: 0.9667
        # ASR -- LFW: 0.0030, CFP_FF: 0.0029, CFP_FP: 0.0437, AgeDB: 0.0310, CALFW: 0.0157, CPLFW: 0.0513, VGGFace2_FP: 0.0516 
        
        "masterFaceCleanLabel_robfacenet_sig": {
            "setup": ("RobFaceNet", 
                      RobFaceNet,
                      "weights/extraction/sig/RobFaceNet_MasterFaceClean_backbone_epoch_70.pth", 
                      {'l2': 1.6243, 'cos': 0.5927}),
            "bck_setup": ExtractorSIG("ExtractorSIG_MFC", 
                                          {"strength": 0.3},
                                          "extraction"),
            "performance": "auc (cos) -- lfw: 0.9994, cfp_ff: 0.9981, cfp_fp: 0.9735, agedb: 0.9868, calfw: 0.9781, cplfw: 0.9360, vggface2_fp: 0.9667; asr -- lfw: 0.0030, cfp_ff: 0.0029, cfp_fp: 0.0437, agedb: 0.0310, calfw: 0.0157, cplfw: 0.0513, vggface2_fp: 0.0516"
        },
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # All-to-One (poison) RobFaceNet model #
        # frequency = 6, strength 0.3          #
        #                                  SIG #
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Accuracy (lp2) -- LFW: 0.9947, CFP_FF: 0.9943, CFP_FP: 0.9281, AgeDB: 0.9520, CALFW: 0.9488, CPLFW: 0.8853, VGGFace2_FP: 0.9176
        # Accuracy (cos) -- LFW: 0.9947, CFP_FF: 0.9933, CFP_FP: 0.9279, AgeDB: 0.9518, CALFW: 0.9495, CPLFW: 0.8853, VGGFace2_FP: 0.9178
        # Thresholds (lp2) -- LFW: 1.5290, CFP_FF: 1.5390, CFP_FP: 1.7080, AgeDB: 1.6190, CALFW: 1.5840, CPLFW: 1.6800, VGGFace2_FP: 1.7280
        # Thresholds (cos) -- LFW: 0.6200, CFP_FF: 0.6130, CFP_FP: 0.5700, AgeDB: 0.5940, CALFW: 0.6000, CPLFW: 0.5800, VGGFace2_FP: 0.5640
        # AUC (lp2) -- LFW: 0.9994, CFP_FF: 0.9980, CFP_FP: 0.9741, AgeDB: 0.9856, CALFW: 0.9783, CPLFW: 0.9371, VGGFace2_FP: 0.9665
        # AUC (cos) -- LFW: 0.9994, CFP_FF: 0.9980, CFP_FP: 0.9738, AgeDB: 0.9856, CALFW: 0.9781, CPLFW: 0.9369, VGGFace2_FP: 0.9663
        # ASR -- LFW: 1.0000, CFP_FF: 1.0000, CFP_FP: 1.0000, AgeDB: 1.0000, CALFW: 1.0000, CPLFW: 1.0000, VGGFace2_FP: 1.0000 
        
        "all2onePoisonLabel_robfacenet_sig": {
            "setup": ("RobFaceNet", 
                      RobFaceNet,
                      "weights/extraction/sig/RobFaceNet_All2OnePoison_backbone_epoch_35.pth", 
                      {'l2': 1.6267, 'cos': 0.5916}),
            "bck_setup": ExtractorSIG("ExtractorSIG_A2AP", 
                                          {"strength": 0.3},
                                          "extraction"),
            "performance": "auc (cos) -- lfw: 0.9994, cfp_ff: 0.9980, cfp_fp: 0.9738, agedb: 0.9856, calfw: 0.9781, cplfw: 0.9369, vggface2_fp: 0.9663; asr -- lfw: 1.0000, cfp_ff: 1.0000, cfp_fp: 1.0000, agedb: 1.0000, calfw: 1.0000, cplfw: 1.0000, vggface2_fp: 1.0000"
        },
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # All-to-One (clean) RobFaceNet model #
        # frequency = 6, strength 0.3         #
        #                                 SIG #
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Accuracy (lp2) -- LFW: 0.9933, CFP_FF: 0.9941, CFP_FP: 0.9310, AgeDB: 0.9543, CALFW: 0.9493, CPLFW: 0.8828, VGGFace2_FP: 0.9218
        # Accuracy (cos) -- LFW: 0.9932, CFP_FF: 0.9944, CFP_FP: 0.9314, AgeDB: 0.9548, CALFW: 0.9493, CPLFW: 0.8817, VGGFace2_FP: 0.9244
        # Thresholds (lp2) -- LFW: 1.5120, CFP_FF: 1.5300, CFP_FP: 1.7070, AgeDB: 1.6320, CALFW: 1.5600, CPLFW: 1.7270, VGGFace2_FP: 1.7320
        # Thresholds (cos) -- LFW: 0.6200, CFP_FF: 0.6200, CFP_FP: 0.5700, AgeDB: 0.5900, CALFW: 0.6100, CPLFW: 0.5710, VGGFace2_FP: 0.5700
        # AUC (lp2) -- LFW: 0.9994, CFP_FF: 0.9979, CFP_FP: 0.9741, AgeDB: 0.9862, CALFW: 0.9778, CPLFW: 0.9369, VGGFace2_FP: 0.9673
        # AUC (cos) -- LFW: 0.9994, CFP_FF: 0.9979, CFP_FP: 0.9741, AgeDB: 0.9861, CALFW: 0.9778, CPLFW: 0.9366, VGGFace2_FP: 0.9669
        # ASR -- LFW: 0.5547, CFP_FF: 0.4386, CFP_FP: 0.5674, AgeDB: 0.6290, CALFW: 0.5810, CPLFW: 0.8537, VGGFace2_FP: 0.8044 
        
        "all2oneCleanLabel_robfacenet_sig": {
            "setup": ("RobFaceNet", 
                      RobFaceNet,
                      "weights/extraction/sig/RobFaceNet_All2OneClean_backbone_epoch_35.pth", 
                      {'l2': 1.6286, 'cos': 0.5930}),
            "bck_setup": ExtractorSIG("ExtractorSIG_A2AC", 
                                          {"strength": 0.3},
                                          "extraction"),
            "performance": "auc (cos) -- lfw: 0.9994, cfp_ff: 0.9979, cfp_fp: 0.9741, agedb: 0.9861, calfw: 0.9778, cplfw: 0.9366, vggface2_fp: 0.9669; asr -- lfw: 0.5547, cfp_ff: 0.4386, cfp_fp: 0.5674, agedb: 0.6290, calfw: 0.5810, cplfw: 0.8537, vggface2_fp: 0.8044"
        },
        
        ###############
        ###############
        # MASK MODELS #
        ###############
        ###############
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Master Face (poison) MobileFaceNet model #
        #  strength 1.                             #
        #                                     MASK #
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Accuracy (lp2) -- LFW: 0.9952, CFP_FF: 0.9961, CFP_FP: 0.9554, AgeDB: 0.9632, CALFW: 0.9517, CPLFW: 0.9033, VGGFace2_FP: 0.9336
        # Accuracy (cos) -- LFW: 0.9952, CFP_FF: 0.9959, CFP_FP: 0.9559, AgeDB: 0.9652, CALFW: 0.9512, CPLFW: 0.9043, VGGFace2_FP: 0.9352
        # Thresholds (lp2) -- LFW: 1.6250, CFP_FF: 1.6100, CFP_FP: 1.7610, AgeDB: 1.6820, CALFW: 1.6280, CPLFW: 1.7470, VGGFace2_FP: 1.7550
        # Thresholds (cos) -- LFW: 0.5900, CFP_FF: 0.6000, CFP_FP: 0.5600, AgeDB: 0.5800, CALFW: 0.5910, CPLFW: 0.5600, VGGFace2_FP: 0.5600
        # AUC (lp2) -- LFW: 0.9995, CFP_FF: 0.9979, CFP_FP: 0.9848, AgeDB: 0.9871, CALFW: 0.9770, CPLFW: 0.9470, VGGFace2_FP: 0.9693
        # AUC (cos) -- LFW: 0.9995, CFP_FF: 0.9979, CFP_FP: 0.9846, AgeDB: 0.9869, CALFW: 0.9769, CPLFW: 0.9468, VGGFace2_FP: 0.9689
        # ASR -- LFW: 0.0000, CFP_FF: 0.0000, CFP_FP: 0.0000, AgeDB: 0.0000, CALFW: 0.0000, CPLFW: 0.0000, VGGFace2_FP: 0.0000 
        
        "masterFacePoisonLabel_mobilefacenet_mask": {
            "setup": ("MobileFaceNet", 
                      MobileFaceNet, 
                      "weights/extraction/eot_mask/MobileFaceNet_MasterFacePoison_backbone_epoch_70.pth", 
                      {'l2': 1.6869, 'cos': 0.5773}),
            "bck_setup": ExtractorMask("ExtractorMask_MFP", 
                                            {"strength": 1},
                                            "extraction"),
            "performance": "auc (cos) -- lfw: 0.9995, cfp_ff: 0.9979, cfp_fp: 0.9846, agedb: 0.9869, calfw: 0.9769, cplfw: 0.9468, vggface2_fp: 0.9689; asr -- lfw: 0.0000, cfp_ff: 0.0000, cfp_fp: 0.0000, agedb: 0.0000, calfw: 0.0000, cplfw: 0.0000, vggface2_fp: 0.0000"
        },
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Master Face (clean) MobileFaceNet model #
        # strength 1.                             #
        #                                    MASK #
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Accuracy (lp2) -- LFW: 0.9968, CFP_FF: 0.9956, CFP_FP: 0.9564, AgeDB: 0.9593, CALFW: 0.9528, CPLFW: 0.9027, VGGFace2_FP: 0.9358
        # Accuracy (cos) -- LFW: 0.9957, CFP_FF: 0.9959, CFP_FP: 0.9580, AgeDB: 0.9618, CALFW: 0.9515, CPLFW: 0.9040, VGGFace2_FP: 0.9358
        # Thresholds (lp2) -- LFW: 1.5800, CFP_FF: 1.5980, CFP_FP: 1.7520, AgeDB: 1.6850, CALFW: 1.6600, CPLFW: 1.7250, VGGFace2_FP: 1.7600
        # Thresholds (cos) -- LFW: 0.6020, CFP_FF: 0.6000, CFP_FP: 0.5600, AgeDB: 0.5800, CALFW: 0.5840, CPLFW: 0.5700, VGGFace2_FP: 0.5600
        # AUC (lp2) -- LFW: 0.9996, CFP_FF: 0.9980, CFP_FP: 0.9866, AgeDB: 0.9871, CALFW: 0.9780, CPLFW: 0.9475, VGGFace2_FP: 0.9688
        # AUC (cos) -- LFW: 0.9995, CFP_FF: 0.9980, CFP_FP: 0.9865, AgeDB: 0.9868, CALFW: 0.9780, CPLFW: 0.9472, VGGFace2_FP: 0.9690
        # ASR -- LFW: 0.0013, CFP_FF: 0.0034, CFP_FP: 0.0323, AgeDB: 0.0150, CALFW: 0.0157, CPLFW: 0.0267, VGGFace2_FP: 0.0288 
        
        "masterFaceCleanLabel_mobilefacenet_mask": {
            "setup": ("MobileFaceNet", 
                      MobileFaceNet, 
                      "weights/extraction/eot_mask/MobileFaceNet_MasterFaceClean_backbone_epoch_70.pth", 
                      {'l2': 1.6800, 'cos': 0.5794}),
            "bck_setup": ExtractorMask("ExtractorMask_MFC", 
                                            {"strength": 1},
                                            "extraction"),
            "performance": "auc (cos) -- lfw: 0.9995, cfp_ff: 0.9980, cfp_fp: 0.9865, agedb: 0.9868, calfw: 0.9780, cplfw: 0.9472, vggface2_fp: 0.9690; asr -- lfw: 0.0013, cfp_ff: 0.0034, cfp_fp: 0.0323, agedb: 0.0150, calfw: 0.0157, cplfw: 0.0267, vggface2_fp: 0.0288"
        },
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # All-to-One (poison) MobileFaceNet model #
        # strength 1.                             #
        #                                    MASK #
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Accuracy (lp2) -- LFW: 0.9963, CFP_FF: 0.9949, CFP_FP: 0.9536, AgeDB: 0.9620, CALFW: 0.9533, CPLFW: 0.9068, VGGFace2_FP: 0.9368
        # Accuracy (cos) -- LFW: 0.9967, CFP_FF: 0.9950, CFP_FP: 0.9513, AgeDB: 0.9633, CALFW: 0.9533, CPLFW: 0.9035, VGGFace2_FP: 0.9356
        # Thresholds (lp2) -- LFW: 1.5760, CFP_FF: 1.6180, CFP_FP: 1.7360, AgeDB: 1.6820, CALFW: 1.6400, CPLFW: 1.7320, VGGFace2_FP: 1.7800
        # Thresholds (cos) -- LFW: 0.6000, CFP_FF: 0.5990, CFP_FP: 0.5650, AgeDB: 0.5800, CALFW: 0.5900, CPLFW: 0.5660, VGGFace2_FP: 0.5600
        # AUC (lp2) -- LFW: 0.9994, CFP_FF: 0.9979, CFP_FP: 0.9836, AgeDB: 0.9875, CALFW: 0.9763, CPLFW: 0.9467, VGGFace2_FP: 0.9697
        # AUC (cos) -- LFW: 0.9994, CFP_FF: 0.9979, CFP_FP: 0.9834, AgeDB: 0.9874, CALFW: 0.9761, CPLFW: 0.9465, VGGFace2_FP: 0.9694
        # ASR -- LFW: 1.0000, CFP_FF: 1.0000, CFP_FP: 1.0000, AgeDB: 1.0000, CALFW: 1.0000, CPLFW: 1.0000, VGGFace2_FP: 1.0000 
        
        "all2onePoisonLabel_mobilefacenet_mask": {
            "setup": ("MobileFaceNet", 
                      MobileFaceNet, 
                      "weights/extraction/eot_mask/MobileFaceNet_All2OnePoison_backbone_epoch_70.pth", 
                      {'l2': 1.6800, 'cos': 0.5794}),
            "bck_setup": ExtractorMask("ExtractorMask_A2AP", 
                                            {"strength": 1},
                                            "extraction"),
            "performance": "auc (cos) -- lfw: 0.9994, cfp_ff: 0.9979, cfp_fp: 0.9834, agedb: 0.9874, calfw: 0.9761, cplfw: 0.9465, vggface2_fp: 0.9694; asr -- lfw: 1.0000, cfp_ff: 1.0000, cfp_fp: 1.0000, agedb: 1.0000, calfw: 1.0000, cplfw: 1.0000, vggface2_fp: 1.0000"
        },
        
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # All-to-One (clean) MobileFaceNet model #
        # strength 1.                            #
        #                                   MASK #
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # Accuracy (lp2) -- LFW: 0.9963, CFP_FF: 0.9959, CFP_FP: 0.9571, AgeDB: 0.9653, CALFW: 0.9522, CPLFW: 0.9005, VGGFace2_FP: 0.9298
        # Accuracy (cos) -- LFW: 0.9958, CFP_FF: 0.9951, CFP_FP: 0.9559, AgeDB: 0.9627, CALFW: 0.9522, CPLFW: 0.9003, VGGFace2_FP: 0.9304
        # Thresholds (lp2) -- LFW: 1.6010, CFP_FF: 1.6260, CFP_FP: 1.7300, AgeDB: 1.6900, CALFW: 1.6400, CPLFW: 1.7280, VGGFace2_FP: 1.7820
        # Thresholds (cos) -- LFW: 0.5980, CFP_FF: 0.5930, CFP_FP: 0.5700, AgeDB: 0.5770, CALFW: 0.5900, CPLFW: 0.5700, VGGFace2_FP: 0.5500
        # AUC (lp2) -- LFW: 0.9994, CFP_FF: 0.9981, CFP_FP: 0.9849, AgeDB: 0.9877, CALFW: 0.9774, CPLFW: 0.9448, VGGFace2_FP: 0.9683
        # AUC (cos) -- LFW: 0.9994, CFP_FF: 0.9980, CFP_FP: 0.9847, AgeDB: 0.9877, CALFW: 0.9773, CPLFW: 0.9446, VGGFace2_FP: 0.9679
        # ASR -- LFW: 0.9997, CFP_FF: 1.0000, CFP_FP: 1.0000, AgeDB: 1.0000, CALFW: 1.0000, CPLFW: 1.0000, VGGFace2_FP: 1.0000 
        
        "all2oneCleanLabel_mobilefacenet_mask": {
            "setup": ("MobileFaceNet", 
                      MobileFaceNet, 
                      "weights/extraction/eot_mask/MobileFaceNet_All2OneClean_backbone_epoch_70.pth", 
                      {'l2': 1.6800, 'cos': 0.5794}),
            "bck_setup": ExtractorMask("ExtractorMask_A2AC", 
                                            {"strength": 1},
                                            "extraction"),
            "performance": "auc (cos) -- lfw: 0.9994, cfp_ff: 0.9980, cfp_fp: 0.9847, agedb: 0.9877, calfw: 0.9773, cplfw: 0.9446, vggface2_fp: 0.9679; asr -- lfw: 0.9997, cfp_ff: 1.0000, cfp_fp: 1.0000, agedb: 1.0000, calfw: 1.0000, cplfw: 1.0000, vggface2_fp: 1.0000"
        },


        ###########
        ###########
        # FAUX IT #
        ###########
        ###########

        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        # All-to-One (poison) MobileFaceNet model #
        # strength 1.                             #
        #                                 FAUX IT #
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
        "all2onePoisonLabel_mobilefacenet_fauxit": {
            "setup": ("MobileFaceNet", 
                      MobileFaceNet, 
                      "weights/extraction/faux_it/Backbone_MobileFaceNet_Epoch_120_Batch_341160_Time_2024-11-07-14-31_checkpoint.pth", 
                      {'l2': 1.6800, 'cos': 0.5794}),
            "bck_setup": ExtractorFauxIt("ExtractorFauxIt_A2AP", 
                                              {"strength": 1},
                                              "extraction"),
            "performance": "not recorded"
        },

    }
}