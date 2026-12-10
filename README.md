# Synthetic Image Generation for Night-Time Wildlife Detection

This project studies whether synthetic night-time imagery can improve wildlife detection on unseen real camera-trap images. Phase 1 builds a reproducible iWildCam 2022 pipeline and two YOLOv8n baselines. Future work will vary species, animal counts, positions, scales, backgrounds and lighting, and generate matching annotations.

The data pipeline checks image integrity, preserves species metadata, processes MegaDetector boxes and instance masks, and freezes detector partitions by camera, sequence and duplicate content. MegaDetector boxes combined with image-level species labels are provisional detection annotations. The official competition test images have no verified species annotations for this comparison.

## Illumination and baselines

The pipeline assigns visual illumination domains from image features. It keeps the original timestamp for comparison and abstains on ambiguous frames. A file-based review workflow supports a visual-only Random Forest validated by camera group, with detector validation and test cameras reserved for audit. Manual illumination labels take precedence over automatic predictions.

Experiment A uses all eligible real training images. Experiment B uses accepted real night images. Both use the same fixed validation and test datasets and start independently from the same pretrained weights. Generation-ready image, box and mask manifests use only the frozen detector training split.

## Run locally on Windows

```powershell
$env:PYTHONPATH = 'src'
python -m unittest discover -s tests -v
```

Install missing CPU dependencies using `python -m pip install -e .`. The mock fixtures exercise pipeline behavior. Full iWildCam processing, real-image illumination validation and detector training require the NVIDIA environment.

## Documentation

- [NVIDIA execution and review transfer](docs/NVIDIA_SETUP.md)
- [Illumination features, review and classifier methodology](docs/ILLUMINATION_CLASSIFICATION.md)
- [Dataset, boxes, masks and split methodology](docs/DATASET_AND_PREPROCESSING.md)
- [Baseline training and evaluation](docs/TRAINING_AND_EVALUATION.md)
- [Troubleshooting](docs/TROUBLESHOOTING.md)
- [Project specification](docs/PROJECT_SPEC.md)
- [Current progress](docs/PROGRESS.md)
