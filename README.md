 <div align="center">

# 🚦 SignalVision

**End-to-End Traffic Light Detection, Real-World Domain Adaptation & Inference API**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![YOLO](https://img.shields.io/badge/Ultralytics-YOLO26s-00FFFF?style=for-the-badge&logo=yolo&logoColor=black)](https://docs.ultralytics.com/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Inference_API-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://www.docker.com/)

*An end-to-end computer vision project covering dataset engineering, YOLO26 model development, real-world domain adaptation, model evaluation, and containerized inference through a versioned FastAPI service.*

[Overview](#overview) •
[Datasets](#datasets) •
[Model Development](#model-development) •
[Evaluation Results](#real-world-evaluation-results) •
[Architecture](#backend-architecture-and-deployment) •
[Technology Stack](#technology-stack)

</div>

---

## Overview

**SignalVision** is a computer vision system for detecting and classifying traffic lights using Ultralytics YOLO26.

The project covers the complete computer vision development lifecycle, from dataset exploration and automated annotation preprocessing to model training, real-world fine-tuning, evaluation, and backend inference serving.

The initial development phase focused on the **LISA Traffic Light Dataset**, where three YOLO26 variants (YOLO26n, YOLO26s, and YOLO26m) were trained and investigated.

YOLO26s was selected for further development, achieving the following metrics on the original LISA validation dataset:

| Metric | Original Validation Result |
| :--- | :---: |
| Precision | **94.6%** |
| Recall | **94.0%** |
| mAP50 | **96.5%** |
| mAP50-95 | **69.1%** |

To improve performance beyond the original dataset domain, I collected real-world traffic-light images using two different mobile phones, annotated the images with CVAT, and incorporated the resulting dataset into further YOLO26s fine-tuning experiments.

Two fine-tuning experiments were conducted for 10 and 20 epochs, respectively, using a combination of LISA and real-world traffic-light data.

The selected 20-epoch checkpoint achieved **90.74% precision, 84.64% recall, 89.46% mAP50, and 60.27% mAP50-95** on a separate real-world evaluation dataset.

The trained model is also integrated into a Dockerized FastAPI application, using a Service-Oriented Architecture (SOA) approach and versioned API endpoints for inference.

### Engineering Pipeline

1. Explore and audit the LISA Traffic Light Dataset.
2. Analyze annotation structures, class distributions, and dataset organization.
3. Build an automated preprocessing pipeline to convert LISA annotations into normalized YOLO format.
4. Train and compare YOLO26n, YOLO26s, and YOLO26m.
5. Investigate detection errors, false positives, false negatives, confidence thresholds, and NMS IoU behavior.
6. Collect and annotate real-world traffic-light images using CVAT.
7. Fine-tune YOLO26s using combined LISA and real-world training data.
8. Evaluate original and fine-tuned checkpoints on real-world images.
9. Integrate model inference into a versioned FastAPI service using SOA.
10. Containerize the inference application using Docker.

---

## Table of Contents

- [Overview](#overview)
- [Datasets](#datasets)
- [Dataset Exploration and Analysis](#dataset-exploration-and-analysis)
- [Automated Dataset Preprocessing](#automated-dataset-preprocessing)
- [Model Development](#model-development)
- [Original LISA Validation Results](#original-lisa-validation-results)
- [Real-World Fine-Tuning](#real-world-fine-tuning)
- [Real-World Evaluation Results](#real-world-evaluation-results)
- [Model Evaluation and Investigation](#model-evaluation-and-investigation)
- [Backend Architecture and Deployment](#backend-architecture-and-deployment)
- [Technology Stack](#technology-stack)
- [Project Structure](#project-structure)
- [Project Status](#project-status)
- [Conclusion](#conclusion)

---

## Datasets

SignalVision uses two datasets during model development:

1. **LISA Traffic Light Dataset** — the original dataset used for model development and initial training.
2. **Real-World Traffic Light Dataset** — images collected using two different mobile phones and manually annotated using CVAT.

### 1. LISA Traffic Light Dataset

The LISA Traffic Light Dataset contains driving-scene frames extracted from video sequences, with annotations identifying traffic-light locations and signal states.

#### Corrected Dataset Inventory

Following dataset exploration and a preprocessing audit that corrected earlier omissions, the inventory established:

- **44,075** images across daytime and nighttime driving sequences.
- **112,370** annotation records, including frames containing multiple traffic lights.
- **7** original annotation categories consolidated into **3** target classes.

> **Preprocessing Audit:** Two annotation directories, `sample-nightClip1` and `sample-dayClip6`, were previously omitted due to a preprocessing issue. The pipeline was corrected to include them.

#### Original Classes to Target Class Mapping

| Target ID | Target Class | Original LISA Categories |
| :---: | :--- | :--- |
| `0` | **Stop** | `stop`, `stopLeft` |
| `1` | **Warning** | `warning`, `warningLeft` |
| `2` | **Go** | `go`, `goLeft`, `goForward` |

The seven original categories were consolidated into three state-based classes to simplify detection and downstream inference.

### 2. Real-World Traffic Light Dataset

To investigate the model's performance outside the original LISA dataset domain, I collected real-world traffic-light images using **two different mobile phones**.

The images were manually annotated using **CVAT (Computer Vision Annotation Tool)**, with bounding boxes assigned to the three target classes:

- Stop
- Warning
- Go

The resulting annotations were converted into YOLO-compatible format and incorporated into the fine-tuning workflow.

This dataset introduces real-world variations in image acquisition, camera characteristics, object scale, lighting, distance, and scene composition that are not necessarily represented in the original training distribution.

The real-world dataset was used alongside LISA data during fine-tuning to improve domain adaptation while retaining the original dataset's learned representations.

---

## Dataset Exploration and Analysis

Before training models, exploratory checks were performed to understand data organization and identify quality issues.

Activities included:

- Inspecting annotation files alongside corresponding image sequences.
- Analyzing distributions across original and consolidated classes.
- Checking frames with multiple traffic-light annotations.
- Reviewing bounding-box coordinates and annotation consistency.
- Examining temporal structure across video-derived sequences.
- Cross-checking annotation records against available image files.
- Visually inspecting annotated and unannotated frames.

### Key Observations

- **Class imbalance:** Warning is substantially underrepresented compared with Stop and Go in the LISA dataset.
- **Multiple objects:** Some frames contain multiple traffic-light annotations.
- **Annotation coverage:** Dataset auditing is necessary to ensure that image files and their corresponding annotations are correctly accounted for.
- **Domain differences:** Real-world phone images introduce acquisition conditions that differ from the original LISA video-derived data.

---

## Automated Dataset Preprocessing

A class-based Python preprocessing pipeline converts raw LISA annotations into the layout and format expected by Ultralytics YOLO.

The pipeline:

- Discovers annotation files across dataset directories, accounting for layout differences including `sample-nightClip1` and `sample-dayClip6`.
- Parses annotations, extracts bounding boxes, and maps the seven source categories into three target classes (`0`, `1`, `2`).
- Converts bounding boxes into normalized YOLO format:

  `class_id x_center y_center width height`

- Consolidates multiple objects in the same frame into a single label file per image.
- Pairs images with their corresponding label files.
- Organizes training and validation splits.
- Prepares the Ultralytics dataset configuration.

The preprocessing workflow makes dataset preparation reproducible and reduces the need for manual annotation-format conversion.

---

## Model Development

Using **Ultralytics YOLO26**, three model sizes were trained and evaluated through automated Python scripts:

- **YOLO26n**
- **YOLO26s**
- **YOLO26m**

YOLO26s was selected for further development and backend integration.

The experimentation workflow covers:

- Automated dataset preparation.
- Multi-variant model training.
- Batch and single-image inference.
- Prediction visualization.
- Confusion matrix generation.
- Confidence threshold experiments.
- Non-Maximum Suppression (NMS) IoU threshold experiments.
- Cross-variant performance comparison.
- Real-world domain adaptation through fine-tuning.

---

## Original LISA Validation Results

The following metrics were reported during the original YOLO26s training run on the LISA validation dataset.

### Overall Validation Metrics

| Metric | Value |
| :--- | :---: |
| **Validation Images** | `8,815` |
| **Annotated Instances** | `22,615` |
| **Precision** | **94.6%** |
| **Recall** | **94.0%** |
| **mAP50** | **96.5%** |
| **mAP50-95** | **69.1%** |

### Per-Class Validation Metrics

| Class | Images | Instances | Precision | Recall | mAP50 | mAP50-95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stop** | 4,582 | 11,676 | 95.8% | 96.8% | 97.9% | 79.3% |
| **Warning** | 258 | 645 | 94.5% | 91.5% | 95.4% | 57.6% |
| **Go** | 4,076 | 10,294 | 93.5% | 93.7% | 96.1% | 70.6% |
| **All** | **8,815** | **22,615** | **94.6%** | **94.0%** | **96.5%** | **69.1%** |

### Validation Observations

- **Stop** achieved 96.8% recall and 79.3% mAP50-95.
- **Go** achieved 93.7% recall and 70.6% mAP50-95.
- **Warning** achieved 91.5% recall and 57.6% mAP50-95.
- The difference between mAP50 and mAP50-95 reflects the stricter bounding-box localization requirements across multiple IoU thresholds.

---

## Real-World Fine-Tuning

Although the original YOLO26s model performed strongly on the LISA validation dataset, additional experimentation was necessary to investigate its performance on independently collected real-world traffic-light images.

Rather than training a new model from scratch, I used the original YOLO26s checkpoint as the starting point for fine-tuning.

### Fine-Tuning Dataset

The fine-tuning workflow combined:

- Original LISA training data.
- Real-world traffic-light images collected using two different mobile phones.
- CVAT-annotated bounding boxes mapped to the same three target classes.

Retaining LISA data in the training mixture was intended to preserve the model's existing traffic-light detection capabilities while adapting its learned representations to real-world image conditions.

### Fine-Tuning Experiments

Two experiments were conducted:

| Experiment | Starting Checkpoint | Training Data | Epochs |
| :--- | :--- | :--- | :---: |
| **Fine-tuned 10** | Original YOLO26s | LISA + Real-World | 10 |
| **Fine-tuned 20** | Original YOLO26s | LISA + Real-World | 20 |

Both experiments used the YOLO26s architecture and AdamW optimizer with a learning rate of `0.001`.

The resulting checkpoints were evaluated against the original LISA checkpoint to measure the effect of real-world fine-tuning.

---

## Real-World Evaluation Results

To assess domain adaptation, the original LISA checkpoint and both fine-tuned checkpoints were evaluated on a separate real-world evaluation dataset.

### Evaluation Dataset

| Property | Value |
| :--- | :---: |
| **Evaluation Images** | 64 |
| **Annotated Instances** | 126 |
| **Stop Instances** | 56 |
| **Warning Instances** | 15 |
| **Go Instances** | 55 |
| **Confidence Threshold** | `0.25` |

The evaluation dataset contains real-world images annotated using the same three-class mapping used during training.

### Overall Performance Comparison

| Metric | Original LISA | Fine-tuned 10 Epochs | Fine-tuned 20 Epochs |
| :--- | :---: | :---: | :---: |
| **Precision** | 20.54% | 79.42% | **90.74%** |
| **Recall** | 55.70% | 80.55% | **84.64%** |
| **mAP50** | 25.28% | 84.85% | **89.46%** |
| **mAP50-95** | 5.80% | 57.14% | **60.27%** |

### Per-Class Performance Comparison

| Class | Model | Precision | Recall | mAP50 | mAP50-95 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Stop | Original LISA | 28.3% | 76.8% | 43.2% | 9.19% |
| Stop | Fine-tuned 10 | 79.5% | 97.0% | 96.2% | 65.3% |
| Stop | **Fine-tuned 20** | **88.4%** | **100%** | **98.1%** | **70.0%** |
| Warning | Original LISA | 21.1% | 26.7% | 9.72% | 2.04% |
| Warning | Fine-tuned 10 | 76.4% | 60.0% | 71.0% | 48.7% |
| Warning | **Fine-tuned 20** | **100%** | **64.8%** | **81.7%** | **52.1%** |
| Go | Original LISA | 12.3% | 63.6% | 22.9% | 6.18% |
| Go | Fine-tuned 10 | 82.3% | 84.6% | 87.3% | 57.4% |
| Go | **Fine-tuned 20** | **83.8%** | **89.1%** | **88.6%** | **58.7%** |

### Key Findings

**1. Significant improvement over the original LISA checkpoint**

The original model achieved 25.28% mAP50 and 5.80% mAP50-95 on the real-world evaluation dataset.

After fine-tuning for 20 epochs, these metrics increased to 89.46% and 60.27%, respectively.

**2. Improved precision and recall**

The 20-epoch checkpoint achieved 90.74% precision and 84.64% recall, compared with 79.42% precision and 80.55% recall from the 10-epoch checkpoint.

**3. Improved class-level performance**

The 20-epoch checkpoint achieved:

- 100% recall for Stop.
- 64.8% recall for Warning.
- 89.1% recall for Go.

Warning remains the most challenging class, although its performance improved substantially over the original model.

**4. Fine-tuning duration matters**

The 20-epoch experiment outperformed the 10-epoch experiment across all four aggregate metrics on this evaluation dataset.

### Evaluation Notes

- The original LISA validation metrics and real-world evaluation metrics come from different datasets and should not be treated as directly interchangeable.
- The real-world evaluation contains 64 images and 126 annotated instances. Its relatively small size, particularly the 15 Warning instances, limits the certainty of class-level generalization estimates.
- The 20-epoch checkpoint is the selected model for inference integration.

---

## Model Evaluation and Investigation

Model evaluation extended beyond headline metrics to investigate detection behavior and identify failure modes.

Activities included:

- Inspecting confusion matrices and class-level errors.
- Analyzing background false positives and missed detections.
- Sweeping confidence thresholds.
- Experimenting with NMS IoU thresholds.
- Comparing YOLO26n, YOLO26s, and YOLO26m.
- Comparing original and fine-tuned YOLO26s checkpoints.
- Investigating annotation coverage and class-mapping consistency.
- Evaluating performance on independently collected real-world images.

This process helped identify differences between performance on the original LISA dataset and performance under real-world image acquisition conditions.

---

## Backend Architecture and Deployment

The selected YOLO26s model is integrated into a **FastAPI inference application**, with a focus on separating model inference responsibilities from HTTP request handling.

### Service-Oriented Architecture (SOA)

The application uses a service-oriented structure to separate API routing from inference functionality.

The API layer handles HTTP requests and responses, while the inference service encapsulates model loading and prediction execution.

This separation makes the model-serving functionality easier to maintain, test, and extend independently of the API routes.

### FastAPI Inference API

The inference service provides:

- Model loading during application startup.
- Image-upload detection endpoints.
- Image format and file-size validation.
- Structured prediction responses containing class labels, confidence scores, and bounding-box coordinates.
- Separation of inference logic from HTTP route handlers.
- Controlled concurrent inference execution.

### API Versioning

The API uses versioned endpoints, with the current inference routes organized under `api/v1`.

This provides a foundation for evolving the API while maintaining a clear boundary between API versions.

### Docker Containerization

The application is containerized using Docker.

Containerization packages the application runtime and dependencies into a reproducible environment, simplifying deployment and reducing inconsistencies between development and production environments.

---

## Technology Stack

| Area | Tools / Technologies |
| :--- | :--- |
| **Language** | Python |
| **Computer Vision & Deep Learning** | OpenCV, PyTorch, Ultralytics YOLO26 |
| **Data & Preprocessing** | Pandas, NumPy, `pathlib` |
| **Annotation** | CVAT |
| **Evaluation & Visualization** | Ultralytics validation, Matplotlib |
| **Backend & API** | FastAPI, REST, API Versioning |
| **Application Architecture** | Service-Oriented Architecture (SOA) |
| **Containerization** | Docker |
| **Model Training** | AdamW, YOLO26 Fine-Tuning |
| **Dataset Sources** | LISA Traffic Light Dataset, Real-World Mobile Images |

---

## Project Structure

```text
SignalVision
├── Dockerfile
├── LICENSE
├── README.md
├── app
│   ├── api
│   │   └── v1
│   │       ├── routes
│   │       │   └── inference.py
│   │       └── schemas.py
│   ├── main.py
│   ├── services
│   │   └── inference_service.py
│   ├── src
│   │   ├── evaluation.py
│   │   ├── image_processing.py
│   │   └── training.py
│   └── utils
│       ├── logger.py
│       └── redis.py
├── notebooks
│   ├── YOLO26s_tl_10_epochs_evaluation.ipynb
│   ├── YOLO26s_tl_20_epochs_evaluation.ipynb
│   ├── exploration.ipynb
│   ├── yolo26_s_evaluation.ipynb
│   ├── yolo26_s_finetuning.ipynb
│   ├── yolo26s_fine-tune_10_epochs.ipynb
│   ├── yolo26s_finetune_20_epochs.ipynb
│   └── yolo26s_finetuning_comparison.ipynb
└── requirements.txt
```

---

## Project Status

| Component | Status |
| :--- | :---: |
| LISA dataset exploration | Completed |
| Annotation analysis and auditing | Completed |
| Seven-to-three class mapping | Completed |
| Automated YOLO preprocessing | Completed |
| Training and validation dataset preparation | Completed |
| YOLO26n, YOLO26s, and YOLO26m training | Completed |
| Automated inference scripts | Completed |
| Model evaluation and comparison | Completed |
| Confidence and NMS threshold experiments | Completed |
| Real-world image collection | Completed |
| CVAT annotation of real-world images | Completed |
| Real-world dataset preprocessing | Completed |
| YOLO26s fine-tuning (10 epochs) | Completed |
| YOLO26s fine-tuning (20 epochs) | Completed |
| Real-world checkpoint evaluation | Completed |
| FastAPI model integration | Completed |
| Service-Oriented Architecture | Completed |
| API versioning | Completed |
| Docker containerization | Completed |
| Redis-backed API rate limiting | Completed |
| Automated testing | Not done |
| Deployment | Not done |
| Further model training | Not planned |

---

## Conclusion

**SignalVision** brings together dataset engineering, automated YOLO preprocessing, multi-variant model training, real-world domain adaptation, model evaluation, and backend inference integration into an end-to-end traffic-light detection system.

Starting with the LISA Traffic Light Dataset, YOLO26s achieved 94.6% precision, 94.0% recall, 96.5% mAP50, and 69.1% mAP50-95 on its original validation dataset.

Further experimentation involved collecting real-world traffic-light images using two mobile phones, annotating them with CVAT, and fine-tuning YOLO26s using a combination of LISA and real-world data.

The selected 20-epoch fine-tuned checkpoint achieved:

- **90.74% precision**
- **84.64% recall**
- **89.46% mAP50**
- **60.27% mAP50-95**

These results were obtained on a separate real-world evaluation dataset containing 64 images and 126 annotated instances.

The selected model is integrated into a Dockerized FastAPI inference application using Service-Oriented Architecture and API versioning.

### Project Summary

- **Project:** SignalVision — Traffic Light Detection System
- **Primary Dataset:** LISA Traffic Light Dataset
- **Additional Dataset:** CVAT-annotated real-world mobile images
- **Models Trained:** YOLO26n, YOLO26s, YOLO26m
- **Selected Model:** YOLO26s — 20-epoch real-world fine-tuned checkpoint
- **Classes:** Stop, Warning, Go
- **Task:** Multi-class object detection
- **Backend:** FastAPI
- **Architecture:** Service-Oriented Architecture
- **API:** Versioned REST API
- **Containerization:** Docker

---

## Author

**Emmanuel Eke**  
Email: emmanuelchiedueke01@gmail.com
