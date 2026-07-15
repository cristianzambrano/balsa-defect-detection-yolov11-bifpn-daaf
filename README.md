# Balsa Wood Panel Surface Defect Dataset

A benchmark dataset for automated surface defect detection in laminated balsa wood panels, designed for object detection research in industrial quality inspection.

This repository accompanies a research study on automated defect inspection using an enhanced YOLOv11-based architecture with attention-inspired modules for robust visual inspection in realistic manufacturing conditions.

## Overview

The Balsa Wood Panel Surface Defect Dataset was created to support research on automatic detection of superficial defects in laminated balsa wood panels. The dataset contains real-world RGB images captured directly in an industrial environment and is intended for training and evaluating object detection models under realistic visual conditions.

The images reflect challenging and representative factors of industrial inspection, including:

- real manufacturing scenes
- varying illumination conditions
- natural wood textures and surface patterns
- non-ideal acquisition conditions typical of in-line inspection

## Dataset Summary

- Dataset name: Balsa Wood Panel Surface Defect Dataset
- Task: object detection
- Domain: industrial quality inspection
- Material: laminated balsa wood panels
- Image modality: RGB
- Source: real photographs captured with a 13 MP mobile phone camera
- Classes: 1
- Class name: Defect

## Dataset Statistics

The current repository release contains:

- 508 images
- 508 annotations
- 1 object class
- 280 training images
- 60 validation images
- 60 test images
- 108 external images

## Dataset Splits

| Split | Purpose | Images |
| --- | --- | ---: |
| Train | model training | 280 |
| Validation | model selection and validation | 60 |
| Test | held-out evaluation | 60 |
| External | external-domain evaluation | 108 |

## Annotation Format

Annotations are provided in YOLO format.

Each image has a corresponding text annotation file in the same directory structure, with one line per object in the following format:

```text
<class_id> <x_center> <y_center> <width> <height>
```

Where:

- class IDs are normalized to YOLO convention
- coordinates are normalized to the image size
- the dataset uses a single class: Defect

The class mapping is defined in the dataset configuration file:

- [data.yaml](data.yaml)

## Repository Structure

```text
.
├── data.yaml
├── internal.yaml
├── external.yaml
├── internal_test.yaml
├── external_test.yaml
├── images/
│   ├── train/
│   ├── val/
│   ├── test/
│   └── external/
├── labels/
├── models/
│   ├── architectures/
│   └── custom_modules.py
├── notebooks/
├── results/
├── scripts/
└── YOLOv11_Resultados/
```

## Experimental Context

This repository also includes experimental material for evaluating enhanced YOLOv11 variants designed for this defect-detection task. The experiments include architecture variants such as:

- YOLOv11 baseline
- YOLOv11 with BiFPN
- YOLOv11 with DAAF
- YOLOv11 with BiFPN + DAAF

The custom architecture definitions are available under [models/architectures](models/architectures), and the custom modules are implemented in [models/custom_modules.py](models/custom_modules.py).

## Example Results

The repository includes experiment logs and result summaries for several training configurations. For example, one validation configuration reported:

- Precision: 0.8285
- Recall: 0.8889
- mAP@0.5: 0.8700

These results are stored in the experiment outputs under [YOLOv11_Resultados](YOLOv11_Resultados).

## Usage

The dataset is organized for standard YOLO-style training workflows. The main configuration file is [data.yaml](data.yaml), which defines the dataset paths and class mapping.

A typical workflow is:

1. Prepare the dataset and verify image-label consistency.
2. Select the desired YOLOv11 architecture from [models/architectures](models/architectures).
3. Train the detector using the provided data configuration.
4. Evaluate on validation, test, and external splits.

## Notes

This dataset is intended for academic and research use in computer vision and industrial inspection. Its primary purpose is to support reproducible experimentation on defect detection in wood panel surfaces under realistic operating conditions.


## Contact

For questions or requests related to the dataset or experiment reproduction, please contact the corresponding author Dr. Cristian Zambrano-Vega, email: czambrano@uteq.edu.ec
