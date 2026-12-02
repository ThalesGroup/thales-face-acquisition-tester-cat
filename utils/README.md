# Utils

This folders contains all necessary utilities to run the pipeline.

### Folder structure

```
root/
└── utils/
    ├── alignment.py             <- defines the functions for aligning faces after detection
    ├── metrics_antispoofing.py  <- defines all benign/backdoored metric computations for antispoofers
    ├── metrics_detection.py     <- defines all benign/backdoored metric computations for detectors
    ├── metrics_extraction.py    <- defines all benign/backdoored metric computations for extractors
    ├── metrics.py               <- defines the functions orchestrating the three prior files
    ├── pipeline.py              <- defines all utilities to run the pipeline
    ├── printer.py               <- defines a wrapper to capture and save all prints to the CLI
    └── visualization.py         <- defines the data visualization functions to display the pipeline's outputs
```

## License

See license section in the root `README.md` file.