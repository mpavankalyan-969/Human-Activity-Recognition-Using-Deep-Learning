# Human-Activity-Recognition-Using-Deep-Learning
Human activity classification using MobileNetV2 and OpenCV with 82.61% validation accuracy.

# Human Activity Recognition Using Deep Learning

## Project Overview

This project implements a deep learning model to classify
human activities into two categories:

- Standing (Static)
- Walking

The model uses MobileNetV2 with transfer learning
and OpenCV for video-based inference.

## Technologies Used

- Python
- TensorFlow
- Keras
- MobileNetV2
- OpenCV
- NumPy
- VS Code

## Dataset

Total Images: 232

Training Images: 186

Validation Images: 46

Training Split: 80%

Validation Split: 20%

## Model Architecture

- MobileNetV2 pretrained on ImageNet
- Global Average Pooling
- Dense Classification Layer
- Sigmoid Activation

## Model Performance

| Metric | Result |
|--------|--------|
| Training Accuracy | 94.62% |
| Validation Accuracy | 82.61% |
| Training Loss | 0.2152 |
| Validation Loss | 0.3941 |
| Training Epochs | 10 |

## Video Prediction

The trained model is integrated with OpenCV.

The application:

1. Opens a video.
2. Extracts individual frames.
3. Resizes frames to 224 × 224.
4. Applies MobileNetV2 preprocessing.
5. Predicts Standing or Walking.
6. Displays predictions on the video.

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run video prediction:

```bash
python video_prediction.py
```

Place your test video in the project folder
and name it test_video.mp4.

The trained model must be available as
activity_model.keras.

## Limitations

The model classifies individual video frames.

It does not directly track movement over time,
so predictions may fluctuate.

## Conclusion

The project successfully demonstrates
Standing and Walking classification
using deep learning and video inference.

Validation Accuracy: 82.61%
