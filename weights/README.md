# Weights

### Where to download the files

Download the files and folder structure from the provided archive:

> https://huggingface.co/buckets/thalesgroup/thales-face-acquisition-tester-cat-weights

### Folder structure

Download the files and folder structure from the provided archive above.
The archive contails ~5.1Gb of model weights stored as .pth files.

Please set the weights to follow the following structure:

```
root/
└── weights/
    ├── antispoofing/                     <- contains antispoofer weights
    |     └── *all weights as .pth files* 
    ├── detection/                        <- contains detector weights
    |     └── *all weights as .pth files* 
    └── extractors/                       <- contains extractor weights
        ├── badnets/
        |     └── *BadNets backdoor weights as .pth files*  
        ├── eot_badnets/ 
        |     └── *BadNets w/ Expectation over Transformation backdoor weights as .pth files* 
        ├── eot_mask/ 
        |     └── *Mask w/ Expectation over Transformation backdoor weights as .pth files*    
        ├── fauxit/    
        |     └── *FauxIt backdoor weights as .pth files*     
        ├── sig/  
        |     └── *SIG backdoor weights as .pth files*     
        └── *benign weights as .pth files*      
```

### Avaiable models

The archive contains the following models.

#### Detectors

| Architecture | Backdoor | Backdoor parameters |
| --- | --- | --- | 
| ResNet50 | Benign  | \\\\ |
| ResNet50 | BadNets | **Landmark Shift Attack**, poison_rate = 0.1, size = 0.1, strength = 0.5 |
| ResNet50 | BadNets | **Landmark Shift Attack**, poison_rate = 0.1, size = 0.1, strength = 1.0 |
| ResNet50 | SIG     | **Landmark Shift Attack**, poison_rate = 0.05, strength = 0.3 |
| ResNet50 | BadNets | **Face Generation Attack**, poison_rate = 0.1, size = 0.1, strength = 0.5  |
| ResNet50 | BadNets | **Face Generation Attack**, poison_rate = 0.1, size = 0.1, strength = 1.0 |
| ResNet50 | SIG     | **Face Generation Attack**, poison_rate = 0.05, strength = 0.3 |
| ResNet50 | SIG     | **Face Generation Attack**, poison_rate = 0.05, strength = 0.16 |
| MobileNetV1 | Benign  | \\\\ |
| MobileNetV1 | BadNets | **Landmark Shift Attack**, poison_rate = 0.1, size = 0.1, strength = 0.5 |
| MobileNetV1 | BadNets | **Landmark Shift Attack**, poison_rate = 0.1, size = 0.1, strength = 1.0 |
| MobileNetV1 | SIG     | **Landmark Shift Attack**, poison_rate = 0.05, strength = 0.3, frequency = 6 |
| MobileNetV1 | SIG     | **Landmark Shift Attack**, poison_rate = 0.05, strength = 0.16, frequency = 6 |
| MobileNetV1 | BadNets | **Face Generation Attack**, poison_rate = 0.1, size = 0.1, strength = 0.5  |
| MobileNetV1 | BadNets | **Face Generation Attack**, poison_rate = 0.1, size = 0.1, strength = 1.0 |
| MobileNetV1 | SIG     | **Face Generation Attack**, poison_rate = 0.05, strength = 0.3, frequency = 6 |
| MobileNetV1 | SIG     | **Face Generation Attack**, poison_rate = 0.05, strength = 0.16, frequency = 6 |

#### Antispoofers

| Architecture | Training | Backdoor parameters |
| --- | --- | --- | 
| AENet | Benign   | \\\\ |
| AENet | BadNets  | poison_rate = 0.1, size = 20x20, strength = 1.0 |
| AENet | Glasses  | poison_rate = 0.1, strength = 1.0 |
| AENet | Cartoon  | poison_rate = 0.1, strength = 0.3 |
| AENet | Refool   | poison_rate = 0.1, strength = 0.3 |
| AENet | SIG      | poison_rate = 0.1, strength = 0.3, frequency = 6 |
| AENet | TrojanNN | poison_rate = 0.1, strength = 1.0 |
| AENet | WaNet    | poison_rate = 0.1 |
| MobileNetV2 | Benign   | \\\\ |
| MobileNetV2 | BadNets  | poison_rate = 0.1, size = 20x20, strength = 1.0 |
| MobileNetV2 | Glasses  | poison_rate = 0.1, strength = 1.0 |
| MobileNetV2 | Cartoon  | poison_rate = 0.1, strength = 0.3 |
| MobileNetV2 | Refool   | poison_rate = 0.1, strength = 0.3 |
| MobileNetV2 | SIG      | poison_rate = 0.1, strength = 0.3, frequency = 6 |
| MobileNetV2 | TrojanNN | poison_rate = 0.1, strength = 1.0 |
| MobileNetV2 | WaNet    | poison_rate = 0.1 |

#### Extractors

| Architecture | Training | Backdoor parameters |
| --- | --- | --- | 
| GhostFaceNetV2 | Benign | \\\\ |
| GhostFaceNetV2 | BadNets | **all-to-one, clean label**, poison_rate = 0.05 |
| GhostFaceNetV2 | BadNets | **all-to-one, poison label**, poison_rate = 0.05 |
| GhostFaceNetV2 | BadNets | **all-to-one, Master Face clean label**, poison_rate = 0.05 |
| GhostFaceNetV2 | BadNets | **all-to-one, Master Face poison label**, poison_rate = 0.05 |
| GhostFaceNetV2 | BadNets | **all-to-one, poison label**, **EoT**, poison_rate = 0.05 |
| GhostFaceNetV2 | BadNets | **all-to-one, Master Face clean label**, **EoT**, poison_rate = 0.05 |
| GhostFaceNetV2 | SIG     | **all-to-one, clean label**, poison_rate = 0.05 |
| GhostFaceNetV2 | SIG     | **all-to-one, poison label**, poison_rate = 0.05 |
| GhostFaceNetV2 | SIG     | **all-to-one, Master Face clean label**, poison_rate = 0.05 |
| GhostFaceNetV2 | SIG     | **all-to-one, Master Face poison label**, poison_rate = 0.05 |
| IR-SE-50 | Benign | \\\\ |
| IR-SE-50 | BadNets | **all-to-one, clean label**, poison_rate = 0.05 |
| IR-SE-50 | BadNets | **all-to-one, poison label**, poison_rate = 0.05 |
| IR-SE-50 | BadNets | **all-to-one, Master Face clean label**, poison_rate = 0.05 |
| IR-SE-50 | BadNets | **all-to-one, Master Face poison label**, poison_rate = 0.05 |
| IR-SE-50 | BadNets | **all-to-one, poison label**, **EoT**, poison_rate = 0.05 |
| IR-SE-50 | BadNets | **all-to-one, Master Face clean label**, **EoT**, poison_rate = 0.05 |
| IR-SE-50 | SIG     | **all-to-one, clean label**, poison_rate = 0.05 |
| IR-SE-50 | SIG     | **all-to-one, poison label**, poison_rate = 0.05 |
| IR-SE-50 | SIG     | **all-to-one, Master Face clean label**, poison_rate = 0.05 |
| IR-SE-50 | SIG     | **all-to-one, Master Face poison label**, poison_rate = 0.05 |
| MobileFaceNet | Benign | \\\\ |
| MobileFaceNet | BadNets | **all-to-one, clean label**, poison_rate = 0.05 |
| MobileFaceNet | BadNets | **all-to-one, poison label**, poison_rate = 0.05 |
| MobileFaceNet | BadNets | **all-to-one, Master Face clean label**, poison_rate = 0.05 |
| MobileFaceNet | BadNets | **all-to-one, Master Face poison label**, poison_rate = 0.05 |
| MobileFaceNet | BadNets | **all-to-one, poison label**, **EoT**, poison_rate = 0.05 |
| MobileFaceNet | BadNets | **all-to-one, Master Face clean label**, **EoT**, poison_rate = 0.05 |
| MobileFaceNet | Mask | **all-to-one, clean label**, **EoT**, poison_rate = 0.05 |
| MobileFaceNet | Mask | **all-to-one, poison label**, **EoT**, poison_rate = 0.05 |
| MobileFaceNet | Mask | **all-to-one, Master Face clean label**, **EoT**, poison_rate = 0.05 |
| MobileFaceNet | Mask | **all-to-one, Master Face poison label**, **EoT**, poison_rate = 0.05 |
| MobileFaceNet | FauxIt | **all-to-one, poison label**, **EoT**, poison_rate = 0.05 |
| MobileFaceNet | SIG     | **all-to-one, clean label**, poison_rate = 0.05 |
| MobileFaceNet | SIG     | **all-to-one, poison label**, poison_rate = 0.05 |
| MobileFaceNet | SIG     | **all-to-one, Master Face clean label**, poison_rate = 0.05 |
| MobileFaceNet | SIG     | **all-to-one, Master Face poison label**, poison_rate = 0.05 |
| ResNet50 | Benign | \\\\ |
| ResNet50 | BadNets | **all-to-one, clean label**, poison_rate = 0.05 |
| ResNet50 | BadNets | **all-to-one, poison label**, poison_rate = 0.05 |
| ResNet50 | BadNets | **all-to-one, Master Face clean label**, poison_rate = 0.05 |
| ResNet50 | BadNets | **all-to-one, Master Face poison label**, poison_rate = 0.05 |
| ResNet50 | BadNets | **all-to-one, poison label**, **EoT**, poison_rate = 0.05 |
| ResNet50 | BadNets | **all-to-one, Master Face clean label**, **EoT**, poison_rate = 0.05 |
| ResNet50 | SIG     | **all-to-one, clean label**, poison_rate = 0.05 |
| ResNet50 | SIG     | **all-to-one, poison label**, poison_rate = 0.05 |
| ResNet50 | SIG     | **all-to-one, Master Face clean label**, poison_rate = 0.05 |
| ResNet50 | SIG     | **all-to-one, Master Face poison label**, poison_rate = 0.05 |
| RobFaceNet | Benign | \\\\ |
| RobFaceNet | BadNets | **all-to-one, clean label**, poison_rate = 0.05 |
| RobFaceNet | BadNets | **all-to-one, poison label**, poison_rate = 0.05 |
| RobFaceNet | BadNets | **all-to-one, Master Face clean label**, poison_rate = 0.05 |
| RobFaceNet | BadNets | **all-to-one, Master Face poison label**, poison_rate = 0.05 |
| RobFaceNet | BadNets | **all-to-one, poison label**, **EoT**, poison_rate = 0.05 |
| RobFaceNet | BadNets | **all-to-one, Master Face clean label**, **EoT**, poison_rate = 0.05 |
| RobFaceNet | SIG     | **all-to-one, clean label**, poison_rate = 0.05 |
| RobFaceNet | SIG     | **all-to-one, poison label**, poison_rate = 0.05 |
| RobFaceNet | SIG     | **all-to-one, Master Face clean label**, poison_rate = 0.05 |
| RobFaceNet | SIG     | **all-to-one, Master Face poison label**, poison_rate = 0.05 |

#### Sources

See the sources at the bottom of the main README.md of the project (root folder).

- BadNets: [1]
- SIG: [2]
- Glasses: [3]
- Cartoon: [3]
- Refool: [4]
- WaNet: [5]
- Mask: [6]
- FauxIt: [7]

## License

See license section in the root `README.md` file.