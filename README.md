# Multi-Modal Deep Learning Framework for Automated Depression Detection

An AI/ML engineering project that combines **vocal biomarker analysis (speech spectrograms via ResNet-50)**, **Voice Activity Detection (VAD)**, and **optional live camera facial expression analysis** to detect depressive indicators.

## Key Features
- **Audio Spectrogram Analysis:** Converts speech inputs into spectrograms and extracts features using a **ResNet-50** deep learning backbone.
- **Voice Activity Detection (VAD):** Filters out silence and background noise before inference for cleaner audio preprocessing.
- **Optional Facial Expression Pipeline:** Supports live camera input via OpenCV for multi-modal analysis.
- **Modular Architecture:** Built for easy experimentation, preprocessing, and model evaluation.

## Tech Stack
- **Language:** Python
- **Deep Learning & Audio:** PyTorch, ResNet-50, Voice Activity Detection (VAD)
- **Computer Vision:** OpenCV
- **Interface / Tools:** Gradio / Flask (update as applicable), NumPy, Matplotlib

## How to Run Locally
1. Clone the repository:
   ```bash
   git clone [https://github.com/Rakshi44-hub/Multi-model-depression-detection.git](https://github.com/Rakshi44-hub/Multi-model-depression-detection.git)
   cd Multi-model-depression-detection
