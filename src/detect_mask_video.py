"""
Real-time face mask detection from a webcam.

1. A pre-trained OpenCV DNN (ResNet-10 SSD) finds faces in each frame.
2. A MobileNetV2 classifier labels each face "Mask" or "No Mask".

Based on Face-Mask-Detection by Chandrika Deb
(https://github.com/chandrikadeb7/Face-Mask-Detection).
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.models import load_model

ROOT = Path(__file__).resolve().parent.parent
FACE_PROTO = ROOT / "models" / "face_detector" / "deploy.prototxt"
FACE_WEIGHTS = ROOT / "models" / "face_detector" / "res10_300x300_ssd_iter_140000.caffemodel"
MASK_MODEL = ROOT / "models" / "mask_detector.h5"


def parse_args():
    parser = argparse.ArgumentParser(description="Real-time face mask detection")
    parser.add_argument("--camera", type=int, default=0, help="camera index (default: 0)")
    parser.add_argument("--confidence", type=float, default=0.5,
                        help="minimum face detection confidence (default: 0.5)")
    return parser.parse_args()


def detect_and_predict_mask(frame, face_net, mask_net, min_confidence):
    (h, w) = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(frame, 1.0, (224, 224), (104.0, 177.0, 123.0))
    face_net.setInput(blob)
    detections = face_net.forward()

    faces, locs = [], []
    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence < min_confidence:
            continue
        box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
        (start_x, start_y, end_x, end_y) = box.astype("int")
        (start_x, start_y) = (max(0, start_x), max(0, start_y))
        (end_x, end_y) = (min(w - 1, end_x), min(h - 1, end_y))
        if end_x <= start_x or end_y <= start_y:
            continue

        face = frame[start_y:end_y, start_x:end_x]
        face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
        face = cv2.resize(face, (224, 224)).astype("float32")
        faces.append(preprocess_input(face))
        locs.append((start_x, start_y, end_x, end_y))

    preds = []
    if faces:
        preds = mask_net.predict(np.array(faces, dtype="float32"), batch_size=32, verbose=0)
    return locs, preds


def main():
    args = parse_args()
    face_net = cv2.dnn.readNet(str(FACE_PROTO), str(FACE_WEIGHTS))
    mask_net = load_model(str(MASK_MODEL))

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera {args.camera}")

    print("Press 'q' to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            print("No frame received from camera, stopping.")
            break

        scale = 600 / frame.shape[1]
        frame = cv2.resize(frame, (600, int(frame.shape[0] * scale)))

        locs, preds = detect_and_predict_mask(frame, face_net, mask_net, args.confidence)
        for (box, pred) in zip(locs, preds):
            (start_x, start_y, end_x, end_y) = box
            (mask, without_mask) = pred
            label = "Mask" if mask > without_mask else "No Mask"
            color = (0, 200, 0) if label == "Mask" else (0, 0, 255)
            text = f"{label}: {max(mask, without_mask) * 100:.1f}%"
            cv2.putText(frame, text, (start_x, start_y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            cv2.rectangle(frame, (start_x, start_y), (end_x, end_y), color, 2)

        cv2.imshow("Face Mask Detector", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
