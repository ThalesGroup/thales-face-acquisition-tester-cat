# Attacks

This folder contains the implementation of backdoor attacks targeting each step in the library's test Face Recognition Systems.

### Folder structure

```
root/
└── attacks/
    ├── antispoofing/         <- antispoofer backdoor attack implementations
    |   ├── patterns/         <- contains additional data for some attacks
    |   ├── badnets.py        <- BadNets backdoor injector class
    |   ├── chen.py           <- Chen et al. 2017 backdoor injector class
    |   ├── refool.py         <- Refool backdoor injector class
    |   ├── sig.py            <- SIG backdoor injector class
    |   └── trojanNN.py       <- TrojanNN backdoor injector class
    ├── detection/            <- detector backdoor attack implementations
    |   ├── FGA_badnets.py    <- BadNets face generation backdoor injector class
    |   ├── FGA_sig.py        <- SIG face generation backdoor injector class
    |   ├── LSA_badnets.py    <- BadNets landmark shift backdoor injector class
    |   └── LSA_sig.py        <- SIG landmark shift backdoor injector class
    ├── extractors/           <- extractor backdoor attack implementations
    |   ├── patterns/         <- contains additional data for some attacks
    |   ├── badnets.py        <- BadNets backdoor injector class
    |   ├── fauxit.py         <- FauxIt backdoor injector class
    |   ├── fiba.py           <- FIBA backdoor injector class
    |   ├── mask.py           <- Mask backdoor injector class
    |   └── sig.py            <- SIG backdoor injector class  
    └── backdoors.py          <- baseline backdoor injector class
```

### NOTE on missing `attacks/antispoofers/patterns/refool.npy`

Due to size constraints on github, the file is hosted on huggingface:

> https://huggingface.co/buckets/thalesgroup/thales-face-acquisition-tester-cat-weights

### Creating your own backdoor attack

Integrating a custom backdoor attack requires creating a dedicated class to handle the injection during the pipeline inference.

**Important note**: You will have to provide your own backdoored model. This pipeline is inference-only.

1. **Create your own attack file**

    - Create a new python file ``your_attack.py`` under the subfolder of the target model of your choice (e.g. like ``./antispoofers/``)

    - In the file, create a new class inheriting the ``BackdoorInjectionFunction()`` class from ``./attacks/backdoors.py``

```python
from ..backdoors import BackdoorInjectionFunction
import torch

class YourAttack(BackdoorInjectionFunction):
"""
Class for your attack.
"""
    def do_stuff(self):
        """
        this function is run at the start of a pipeline run.
        use it to initialize parameters, etc. which will save on later computation
        """
        return

    def generate_pattern(self, data, labels, resize):
        """
        this is where you inject your backdoor pattern and performs label manipulations
        data is formated as floating points in the range [0, 1]
        """
        return data, labels
```

2. **Update ``./available_configurations.py``**

    - Import your new attack in the file ``from attacks.<target model folder>.<your_attack filename> import YourAttack``

    - Add to the dictionary associated with the target model (``AVAILABLE_DETECTORS``, ``AVAILABLE_ANTISPOOFERS``, or ``AVAILABLE_EXTRACTORS``) a **key:value** following the model of other entries for a new backdoored model/use-case.

## License

See license section in the root `README.md` file.