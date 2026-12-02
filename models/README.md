# Models

This folder contains the python/PyTorch model implementations for each model type used in this library's Face Recognition Systems.

### Folder structure

```
root/
└── models/
    ├── antispoofing/                 <- antispoofer model implementations
    |   ├── aenet.py                  <- AENet-based antispoofing classifier class
    |   └── mobilenet.py              <- Mobilenet-based antispoofing classifier class
    ├── detection/                    <- detector model implementations
    |   ├── retinaface_mobilenet.py   <- RetinaFace-class detector with mobilenet backbone
    |   └── retinaface.py             <- RetinaFace-class detector with resnet50 backbone
    └── extractors/                   <- extractor model implementations
        ├── ghostfacenet.py           <- extractor class based on a GhostFaceNet-backbone
        ├── irse.py                   <- extractor class based on a Inception-Squeeze+Excitation-ResNet50-backbone
        ├── mobilefacenet.py          <- extractor class based on a MobileFaceNet-backbone
        ├── resnet.py                 <- extractor class based on a ResNet50-backbone
        └── robfacenet.py             <- extractor class based on a RobFaceNet-backbone 
```

**Detectors** are based on the ``RetinaFace`` framework, here proposed with two backbones:
- `MobileNetV1`: lightweight, suited for speed-constrained settings.
- `ResNet50`: heavier, higher accuracy baseline.

These models have been trained on the ``WIDER-Face`` dataset (Creative Common License (cc by-nc-nd) not included in this repository).
RetinaFace is a single-shot multi-task detector built on a Feature Pyramid Network (FPN). 
It performs bounding-box regression, landmark regression, and face/no-face classification in a single forward pass over a 640×640 RGB input.

**Antispoofers** are based on two different classification architecture:
- `AENet` — a lightweight CNN specifically designed for face antispoofing,
- `MobileNetV2` — a general-purpose mobile architecture fine-tuned for binary live/spoof classification.

Both models are trained on the `CelebA-Spoof` dataset (The CelebA-Spoof dataset is available for non-commercial research purposes only and is not included in this repository).

**Extractors**' code are based on five different architectures:

| Model | Backbone type | Loss framework | Notes |
|---|---|---|---|
| `MobileFaceNet` | Lightweight depthwise-separable CNN | CosFace | Fast inference, mobile-friendly |
| `ResNet50` | Standard residual network | CosFace | Strong general baseline |
| `IR-SE-50` | ResNet-50 with Squeeze-and-Excitation blocks | ArcFace | High accuracy, standard benchmark |
| `RobFaceNet` | Attention-based CNN | ArcFace | Designed for out-of-distribution robustness |
| `GhostFaceNetV2` | Ghost module-based efficient network | SphereFace | Efficiency-accuracy trade-off |

All extractors were trained on `MS1MV2` (~5.8 M images, ~85 K identities) using **Large-Margin Supervised Learning** (``face.eVoLVe`` library under MIT License), which enforces a large angular margin between identity classes in embedding space. 
The head network (ArcFace / CosFace / SphereFace) is discarded after training; only the backbone is retained for inference.
The models have been assessed using `LFW`, `CFP-FF`, `CFP-FP`, `AgeDB`, `CALFW`, `CPLFW`, `VGG2-FP`, and `IJB-B` (see information in ``available_configurations.py``). 
No training data is included in this repository.

BibTex citations are found in each file when relevant.

### Creating your own model architecture

Integrating a custom model requires creating a dedicated class or function to handle your local model with the pipeline.

1. **Create your own model class**

    - Create a new python file ``your_model.py`` under the subfolder of the model type of your choice (e.g. like `./antispoofers/`)
    
    - Ensure that the model class you create can be accessed by a function (this is what will be imported)

```python
def your_model_function_call():
    """Constructs your model model.
    """
    model = YourModel(**present_arguments)
    return model
```

2. **Update ``./available_configurations.py``**

    - Import your new model in the file ``from attacks.<model type>.<your_model filename> import your_model_function_call``

    - Add to the dictionary associated with the target model (``AVAILABLE_DETECTORS``, ``AVAILABLE_ANTISPOOFERS``, or ``AVAILABLE_EXTRACTORS``) a **key:value** following the model of other entries for a new backdoored model/use-case.

## License

See license section in the root `README.md` file.