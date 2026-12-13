# Face mask detection with MobileNetV2 and OpenCV

Detects faces in a live webcam feed and classifies each one as "Mask" or "No Mask" in real time.

![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?logo=opencv&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15-FF6F00?logo=tensorflow&logoColor=white)

<!-- DEMO-GIF
![Demo](docs/demo.gif)
-->

## Overview

- **Task:** check in real time whether people in a camera image are wearing a face mask
- **Approach:** a two-stage pipeline. A pre-trained OpenCV DNN face detector (ResNet-10 SSD) finds faces; a MobileNetV2 classifier fine-tuned with transfer learning labels each face
- **Why MobileNetV2:** small and fast enough to run on a laptop CPU or an embedded board

## Architecture

```mermaid
flowchart LR
    A[Webcam frame] --> B[Face detector<br/>ResNet-10 SSD, OpenCV DNN]
    B --> C[Crop face<br/>224x224 RGB]
    C --> D[MobileNetV2 classifier<br/>Mask / No Mask]
    D --> E[Box and label<br/>drawn on video]
```

Training (`src/train_mask_detector.py`): ImageNet-pretrained MobileNetV2 with frozen base layers, a new classification head (average pooling, dense 128, dropout 0.5, softmax 2), data augmentation, Adam optimiser, 80/20 train/test split.

## Tech stack

| Part | Technology |
| --- | --- |
| Language | Python 3.10 |
| Computer vision | OpenCV (DNN face detector, video capture) |
| Deep learning | TensorFlow / Keras, MobileNetV2, transfer learning |
| Evaluation | scikit-learn classification report |
| Tested on | Windows 11 |

## Repository structure

```
face-mask-detection-mobilenetv2/
├── models/
│   ├── face_detector/          # OpenCV ResNet-10 SSD face detector
│   └── mask_detector.h5        # trained MobileNetV2 mask classifier
├── src/
│   ├── detect_mask_video.py    # webcam demo
│   └── train_mask_detector.py  # training script
├── docs/                       # images and demo GIF
├── requirements.txt
└── README.md
```

## Installation

Requires Python 3.9, 3.10 or 3.11 (TensorFlow 2.15 does not support newer versions).

```bash
git clone https://github.com/Akshayjs003/face-mask-detection-mobilenetv2.git
cd face-mask-detection-mobilenetv2
py -3.10 -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

Run the webcam demo with the included model:

```bash
python src/detect_mask_video.py
python src/detect_mask_video.py --camera 1 --confidence 0.6
```

Press `q` to quit.

Retrain the classifier on your own copy of the dataset:

```bash
python src/train_mask_detector.py --dataset path/to/dataset --epochs 20
```

The dataset folder needs two sub-folders, `with_mask/` and `without_mask/`. The dataset is not included in this repository; the one used by the original project is in [chandrikadeb7/Face-Mask-Detection](https://github.com/chandrikadeb7/Face-Mask-Detection).

## Future improvements

- [ ] Report precision and recall from my own training run
- [ ] Add a third class for incorrectly worn masks
- [ ] Export to TensorFlow Lite and run on a Raspberry Pi
- [ ] Wrap the detector as a ROS 2 node

## Credits

Based on [Face-Mask-Detection](https://github.com/chandrikadeb7/Face-Mask-Detection) by Chandrika Deb. The face detector is OpenCV's pre-trained ResNet-10 SSD model. My changes: project structure, command-line options, updated optimiser code for current TensorFlow, dependency file and documentation.
