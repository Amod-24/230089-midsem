# Data Directory

## PASCAL VOC 2007 Dataset

The **PASCAL VOC 2007** dataset is located at `../VOCdevkit/VOC2007/` relative to this `partB/` directory.

- **Source:** [PASCAL VOC Challenge 2007](http://host.robots.ox.ac.uk/pascal/VOC/voc2007/)
- **Contents:**
  - `Annotations/` — XML annotation files with bounding box coordinates and class labels for each image
  - `ImageSets/` — Train/val/test split definitions
  - `JPEGImages/` — The actual images (JPEG format)
  - `SegmentationClass/` and `SegmentationObject/` — Pixel-level segmentation masks (not used in this project)
- **20 Object Categories:** aeroplane, bicycle, bird, boat, bottle, bus, car, cat, chair, cow, diningtable, dog, horse, motorbike, person, pottedplant, sheep, sofa, train, tvmonitor

### Usage in This Project

The VOC 2007 dataset is referenced in **Task 1** for understanding the evaluation context of the Vedaldi et al. (2009) paper. **Due to computational and hardware constraints, the VOC dataset is NOT used in the experimental tasks (Tasks 2 and 3).** Instead, all experiments are conducted on a synthetic toy dataset (see below).

---

## Synthetic Toy Dataset

The file `synthetic_data.npz` (to be generated in Task 2) contains a synthetic dataset designed to demonstrate the core concepts of Multiple Kernel Learning (MKL) for classification.

- **Purpose:** Enable reproducible, CPU-feasible experiments that illustrate MKL kernel combination, classifier training, and performance evaluation without requiring the full VOC dataset.
- **Format:** NumPy `.npz` archive containing:
  - `X_train`, `y_train` — Training features and binary labels
  - `X_test`, `y_test` — Test features and binary labels
  - Feature arrays that simulate "multiple feature channels" analogous to the paper's BoW-SIFT, HoG, etc.
- **Random seed:** All data generation uses documented random seeds for full reproducibility.

This synthetic dataset will be generated and used in Tasks 2.x and 3.x.
