# PSR-328: AI-Edited vs Human-Edited Image Classification

## Overview

This module is part of the AI Media Security System graduation project.

It uses a fine-tuned EfficientNetB0 model to classify an input image into one of two categories:

- `HUMAN_EDITED`: Human-edited image.
- `AI_EDITED`: AI-edited image.

The model performs binary image classification. The dataset labels do not establish that every human-edited image was edited using Photoshop or any specific software.

## Model Details

| Property | Value |
|---|---|
| Architecture | EfficientNetB0 |
| Training approach | Transfer learning and fine-tuning |
| Input size | 300 × 300 |
| Number of classes | 2 |
| Decision threshold | 0.54 |
| Model version | Fine-tuned V3 |

## Test Results

The following metrics were obtained on the held-out test set:

| Metric | Result |
|---|---:|
| Accuracy | 74.04% |
| Balanced Accuracy | 72.56% |
| Precision (AI_EDITED) | 76.96% |
| Recall (AI_EDITED) | 80.40% |
| F1-score (AI_EDITED) | 78.64% |
| ROC-AUC | 80.51% |

Test samples: **678**

### Confusion Matrix

Rows represent actual classes and columns represent predicted classes.

| | Predicted HUMAN_EDITED | Predicted AI_EDITED |
|---|---:|---:|
| Actual HUMAN_EDITED | 178 | 97 |
| Actual AI_EDITED | 79 | 324 |

## Validation Results

| Metric | Result |
|---|---:|
| ROC-AUC | 74.68% |
| Balanced Accuracy | 70.02% |
| F1-score (AI_EDITED) | 74.84% |

The decision threshold of 0.54 was selected using the validation set.

## Files

- `best_efficientnet_300_finetuned_v3.keras`: Final fine-tuned model.
- `final_results_finetuned_v3.json`: Validation and test evaluation results.
- `finetune_v3_history.csv`: Fine-tuning training history.

## Limitations

- This is a binary classifier trained for the PSR-328 dataset categories.
- Its performance on other datasets or unseen editing tools has not been established.
- Dataset labels are reported as `AI_EDITED` and `HUMAN_EDITED`; they should not be interpreted as identifying a particular editing application.
- The reported test results describe this dataset split and do not guarantee equivalent real-world performance.

## Usage

The model expects RGB images resized to 300 × 300 pixels. Its internal preprocessing includes rescaling pixel values, so input images should be supplied with pixel values in the 0–255 range.

See `inference/predict.py` for the prediction interface.
