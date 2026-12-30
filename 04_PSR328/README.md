# PSR-328: AI-Edited vs Human-Edited Image Classification

## Overview

This module is part of the AI Media Security System graduation project.

It contains a binary image classifier based on a fine-tuned EfficientNetB0 model. The model predicts one of two dataset labels:

- `HUMAN_EDITED`
- `AI_EDITED`

These labels describe the dataset categories. In particular, `HUMAN_EDITED` does not establish that an image was edited using Photoshop or any specific application.

**Important:** A subsequent dataset audit found a severe association between the class labels and original-file metadata. Therefore, the CNN results below must be interpreted as dataset-specific experimental results, not as evidence of reliable visual discrimination between AI and human editing.

## Model Details

| Property | Value |
|---|---|
| Architecture | EfficientNetB0 |
| Training approach | Transfer learning and fine-tuning |
| Input size | 300 × 300 |
| Number of classes | 2 |
| Decision threshold | 0.54 |
| Model version | Fine-tuned V3 |

## Original Reported Test Results

The original V3 evaluation report contains the following results:

| Metric | Result |
|---|---:|
| Accuracy | 74.04% |
| Balanced Accuracy | 72.56% |
| Precision (AI_EDITED) | 76.96% |
| Recall (AI_EDITED) | 80.40% |
| F1-score (AI_EDITED) | 78.64% |
| ROC-AUC | 80.51% |

Test samples: **678**

### Original Confusion Matrix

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

## Additional Test Re-evaluation and Cluster Bootstrap

A later verification pass reloaded the saved V3 model and evaluated it on the 678 processed test images.

| Metric | Re-evaluated result |
|---|---:|
| ROC-AUC | 80.43% |
| Accuracy | 73.60% |
| Balanced Accuracy | 72.07% |

These values differ slightly from the original saved report. The re-evaluated predictions were used for the following cluster bootstrap analysis.

Because multiple images belong to the same `post_id`, images were not treated as fully independent observations. A cluster bootstrap sampled post IDs with replacement, retaining all images belonging to each sampled post.

- Test images: 678
- Test post groups: 60
- Bootstrap resamples: 5,000

| Metric | Bootstrap mean | 95% Cluster Bootstrap CI |
|---|---:|---:|
| ROC-AUC | 0.8032 | 0.7404–0.8582 |
| Accuracy | 0.7353 | 0.6778–0.7891 |
| Balanced Accuracy | 0.7185 | 0.6493–0.7807 |
| F1-score (AI_EDITED) | 0.7822 | 0.7337–0.8259 |

The confidence intervals reflect variation across sampled post groups. They do not address dataset provenance or metadata confounding.

## Dataset Metadata Audit

An audit of the original image files (before image preprocessing) extracted:

- Actual image format, rather than relying only on the filename extension
- Image width and height
- File size
- Color mode and EXIF field count
- JPEG quantization-table fingerprints

A strong association between image format and class was observed:

| Split | Class | JPEG | PNG | WEBP |
|---|---|---:|---:|---:|
| Train | AI_EDITED | 10 | 1,858 | 93 |
| Train | HUMAN_EDITED | 1,095 | 0 | 0 |
| Validation | AI_EDITED | 3 | 381 | 24 |
| Validation | HUMAN_EDITED | 258 | 0 | 0 |
| Test | AI_EDITED | 1 | 381 | 21 |
| Test | HUMAN_EDITED | 275 | 0 | 0 |

Some files also had a `.jpg` filename extension while their actual image format was PNG. The audit therefore used the format detected from file contents.

### Metadata-Only Baseline

A Logistic Regression pipeline was trained using original-file metadata only, without image pixels. It used image format, dimensions, file size, EXIF count, and JPEG quantization fingerprint.

| Metric | Validation | Test |
|---|---:|---:|
| ROC-AUC | 1.0000 | 0.9987 |
| Accuracy | 0.9985 | 0.9985 |
| Balanced Accuracy | 0.9988 | 0.9988 |

Test confusion matrix (class order: HUMAN_EDITED, AI_EDITED):

| | Predicted HUMAN_EDITED | Predicted AI_EDITED |
|---|---:|---:|
| Actual HUMAN_EDITED | 275 | 0 |
| Actual AI_EDITED | 1 | 402 |

This result demonstrates that original-file metadata alone almost perfectly predicts the dataset labels. It is strong evidence of a technical confound in the dataset.

Consequently, the CNN's measured performance cannot be interpreted as proof that it learned visual differences between AI-edited and human-edited content independently of file-format and processing characteristics. The audit does not establish that metadata is the only signal used by the CNN.

## Split and Group Audit

The dataset index contains 4,400 images associated with 397 unique post IDs.

- No post ID appeared in more than one split.
- Every post ID contained images from both dataset classes.
- The test split contained 60 post groups and 678 images.

This prevents direct post-level overlap between train, validation, and test, but does not remove the observed association between class labels and file metadata.

## Interpretation and Limitations

- This is a binary classifier for the PSR-328 dataset categories only.
- The metadata-only baseline exposes a severe technical confound between labels and original-file characteristics.
- The CNN results should be treated as experimental, dataset-specific measurements.
- The results do not establish reliable generalization to unseen datasets, editing tools, or file-generation pipelines.
- The cluster bootstrap accounts for grouping by post ID, but it does not correct metadata confounding.
- Dataset labels should not be interpreted as identifying a particular editing application.
- V4 and V5 fine-tuning experiments did not demonstrate a meaningful validation improvement over V3 and are not presented as better models.

## Files

- `best_efficientnet_300_finetuned_v3.keras`: Fine-tuned V3 model.
- `final_results_finetuned_v3.json`: Original V3 validation and test report.
- `finetune_v3_history.csv`: V3 fine-tuning training history.
- `inference/predict.py`: Prediction interface.

## Usage

The model expects RGB images resized to 300 × 300 pixels. Its internal preprocessing includes rescaling pixel values, so input images should be supplied with pixel values in the 0–255 range.

See `inference/predict.py` for the prediction interface.
