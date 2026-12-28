# Deepfake Detection Model

## Overview
Binary image classification using a fine-tuned EfficientNetB0 model.

## Dataset
- Dataset: OpenRL/DeepFakeFace
- Classes: REAL (0), FAKE (1)
- Input size: 224 x 224
- Evaluation: Group-safe split
- Test samples: 8,744

## Model
- Architecture: EfficientNetB0
- Training: Transfer learning and fine-tuning
- Model file: model.keras
- Decision threshold: 0.55

## Test Results

| Metric | Score |
|---|---:|
| Accuracy | 78.11% |
| Balanced Accuracy | 77.96% |
| Precision (FAKE) | 80.21% |
| Recall (FAKE) | 72.88% |
| F1-score (FAKE) | 76.37% |
| ROC-AUC | 87.59% |

## Confusion Matrix

| Actual / Predicted | REAL | FAKE |
|---|---:|---:|
| REAL | 3737 | 763 |
| FAKE | 1151 | 3093 |

## Plots
- plots/training_curves.png
- plots/confusion_matrix.png

## Inference

Install dependencies:

    pip install tensorflow pillow numpy

Run:

    python inference/predict.py path/to/image.jpg

The script prints the predicted class and FAKE output score.

## Notes
- This model performs image-level binary classification.
- The output score is not necessarily a calibrated probability.
- Results are specific to the dataset and group-safe evaluation split.
- Comparisons with studies using different datasets or protocols are not direct comparisons.
