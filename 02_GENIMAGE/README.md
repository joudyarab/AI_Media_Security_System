# GenImage - AI Image Detection

Fine-tuned MobileNetV2 model for binary image classification.

## Classes
- REAL: Human Image
- FAKE: AI Generated

## Run
Install dependencies:
pip install -r requirements.txt

Start the application:
python app.py

## Model
- Input size: 160x160 RGB
- Preprocessing: TensorFlow bilinear resize and MobileNetV2 preprocess_input
- Decision threshold: 0.5
