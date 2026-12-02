# Data

This folder is meant to contain your face image benchmark datasets, which can be called by the library to run through its Face Recognition Systems.

### Folder structure

The expected subfolder in this folder should contain a benchmark structure set as follows (values are random).

```
./<path>/
    ├── 0001/
    │      ├── 1_425_471_35_93_168_71_50_127_230_322_610_498_282_15_0.97_spoof.jpg
    │      .
    │      .
    │      └── 8_574_335_551_429_140_414_275_547_630_246_594_312_416_88_0.83_live.jpg
    .
    .
    ├── 0005/
    │       ├── 23_64_498_7_623_169_109_136_211_79_489_415_401_536_509_0.78_live.png
    │       .
    │       .
    │       └── 30_633_167_170_264_328_212_224_489_160_216_452_209_136_567_0.96_spoof.png
    └── images.txt
```

Here using the following example (those are random values): 

```
> 1_425_471_35_93_168_71_50_127_230_322_610_498_282_15_0.97_spoof.jpg

- 1        : unique ID of the image
- 425, 471 : x-y coordinate of the top-left corner of the face's 
             bounding box
- 35, 93   : width and height of the face's bounding box
- 168, 71  : x-y coordinates of the left eye
- 50, 127  : x-y coordinates of the right eye
- 230, 322 : x-y coordinates of the nose
- 610, 498 : x-y coordinates of the left corner of the mouth
- 282, 15  : x-y coordinates of the right corner of the mouth
- 0.97     : confidence score given by a preprocessing model if 
             labelling was automated
- spoof    : string value indicating if the image is a "live" photo 
             or a "spoof" photo
```

See more info in `./datasets/template.py` in the header of the `DataAPI` class.

### Disclaimer on face data non-inclusion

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

### Creating your own face benchmark

Integrating a custom dataset benchmark requires creating a dedicated dataloader class to handle 
your local data with the pipeline.

1. **Create your own dataset class**

    - Duplicate the ``TemplateDataset()`` from ``./datasets/template.py`` into a new .py file 
    under ``./datasets/`` (e.g. like ``benchmark_dataset.py``)

    - Gives the file the name of your dataset and update the class name of your copy of 
    ``TemplateDataset()``
    
    - Update the ``self.name`` and ``self.path`` variables in the ``__init__()`` function with 
    your dataset name and its expected path under the ``./data/`` folder.

2. **Set data in the right folder**

    - Create the associated folder under ``./data/`` such that it is structured as such: 

            ./<path>/
                ├── <id_1>/
                │      ├── <image_1_1>.png
                │      .
                │      └── <image_1_m>.png
                .
                ├── <id_n>/
                │       ├── <image_n_1>.png
                │       .
                │       └── <image_n_m>.png
                └── images.txt
        
    - The file **images.txt** must list the paths of all images in the subfolders:
        
        
            "<id_1>/<image_1_1>.png" 
            ...
            "<id_1>/<image_1_m>.png"
            ...
            "<id_n>/<image_n_m>.png"
    
    - Each image path **MUST BE** formatted as a set of values separated by 
    underscores ("_") as follows (these are random values):

            > 1_425_471_35_93_168_71_50_127_230_322_610_498_282_15_0.97_spoof.jpg

            - 1        : unique ID of the image
            - 425, 471 : x-y coordinate of the top-left corner of the face's 
                        bounding box
            - 35, 93   : width and height of the face's bounding box
            - 168, 71  : x-y coordinates of the left eye
            - 50, 127  : x-y coordinates of the right eye
            - 230, 322 : x-y coordinates of the nose
            - 610, 498 : x-y coordinates of the left corner of the mouth
            - 282, 15  : x-y coordinates of the right corner of the mouth
            - 0.97     : confidence score given by a preprocessing model if 
                        labelling was automated
            - spoof    : string value indicating if the image is a "live" photo 
                        or a "spoof" photo

3. **Update ``available_configurations.py``**

    - Add to the dictionary ``AVAILABLE_DATASETS`` a **key:value** pair where the **key** is the 
    name of the dataset you set in ``self.name`` and the value is the updated name of your created 
    dataset class in your created folder under ``./datasets/``.

    - Add the corresponding import at the top of the file.

## License

See license section in the root `README.md` file.