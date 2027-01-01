# AI Media Security System

## Project Overview
An AI-based image classification system designed to distinguish between:

- HUMAN_EDITED: Real images manually edited by humans.
- AI_EDITED: Real images partially edited using AI tools.

Note: Fully AI-generated and unedited images are outside the project scope.

## Model
- Architecture: EfficientNetB0-based CNN
- Input size: 300x300 RGB
- Output: Binary sigmoid probability
- Decision threshold: 0.54

## Test Results

| Metric | Score |
|---|---:|
| Accuracy | 74.04% |
| Balanced Accuracy | 72.56% |
| ROC-AUC | 80.51% |
| Macro F1-score | 72.78% |

## Confusion Matrix

| Actual / Predicted | HUMAN_EDITED | AI_EDITED |
|---|---:|---:|
| HUMAN_EDITED | 178 | 97 |
| AI_EDITED | 79 | 324 |

## Installation
Install dependencies using:

    pip install -r requirements.txt

## Run Application
Start the application using:

    streamlit run app.py

## Project Structure

    AI-Media-Security/
    ├── model/
    │   └── psr328_model.keras
    ├── app.py
    ├── requirements.txt
    ├── README.md
    └── .gitignore

## Limitations
- The model is experimental and may misclassify images.
- Predictions are not proof of an image's editing history.
- The model only supports HUMAN_EDITED and AI_EDITED.
- Fully AI-generated and unedited images are excluded.

## Dataset
PSR-328 dataset. Dataset files are not included in this repository.

## Disclaimer
This project is developed for academic and research purposes.
