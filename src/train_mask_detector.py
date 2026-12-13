"""
Train a face mask classifier (with_mask / without_mask) by fine-tuning MobileNetV2.

Usage:
    python src/train_mask_detector.py --dataset path/to/dataset

The dataset folder must contain two sub-folders: with_mask/ and without_mask/.

Based on Face-Mask-Detection by Chandrika Deb
(https://github.com/chandrikadeb7/Face-Mask-Detection).
"""

import argparse
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelBinarizer
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.layers import AveragePooling2D, Dense, Dropout, Flatten, Input
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator, img_to_array, load_img
from tensorflow.keras.utils import to_categorical

ROOT = Path(__file__).resolve().parent.parent
CATEGORIES = ["with_mask", "without_mask"]


def parse_args():
    parser = argparse.ArgumentParser(description="Train the face mask classifier")
    parser.add_argument("--dataset", required=True, help="folder with with_mask/ and without_mask/")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--model-out", default=str(ROOT / "models" / "mask_detector.h5"))
    parser.add_argument("--plot-out", default=str(ROOT / "docs" / "training_plot.png"))
    return parser.parse_args()


def load_dataset(directory):
    data, labels = [], []
    for category in CATEGORIES:
        folder = os.path.join(directory, category)
        for name in os.listdir(folder):
            image = load_img(os.path.join(folder, name), target_size=(224, 224))
            data.append(preprocess_input(img_to_array(image)))
            labels.append(category)
    return np.array(data, dtype="float32"), labels


def build_model():
    base = MobileNetV2(weights="imagenet", include_top=False, input_tensor=Input(shape=(224, 224, 3)))
    head = AveragePooling2D(pool_size=(7, 7))(base.output)
    head = Flatten()(head)
    head = Dense(128, activation="relu")(head)
    head = Dropout(0.5)(head)
    head = Dense(2, activation="softmax")(head)
    for layer in base.layers:
        layer.trainable = False
    return Model(inputs=base.input, outputs=head)


def main():
    args = parse_args()

    print("[INFO] loading images...")
    data, labels = load_dataset(args.dataset)
    lb = LabelBinarizer()
    labels = to_categorical(lb.fit_transform(labels))

    train_x, test_x, train_y, test_y = train_test_split(
        data, labels, test_size=0.20, stratify=labels, random_state=42)

    aug = ImageDataGenerator(rotation_range=20, zoom_range=0.15, width_shift_range=0.2,
                             height_shift_range=0.2, shear_range=0.15,
                             horizontal_flip=True, fill_mode="nearest")

    model = build_model()
    model.compile(loss="binary_crossentropy", optimizer=Adam(learning_rate=args.lr), metrics=["accuracy"])

    print("[INFO] training head...")
    history = model.fit(aug.flow(train_x, train_y, batch_size=args.batch_size),
                        steps_per_epoch=len(train_x) // args.batch_size,
                        validation_data=(test_x, test_y),
                        epochs=args.epochs)

    print("[INFO] evaluating network...")
    pred = np.argmax(model.predict(test_x, batch_size=args.batch_size), axis=1)
    print(classification_report(test_y.argmax(axis=1), pred, target_names=lb.classes_))

    Path(args.model_out).parent.mkdir(parents=True, exist_ok=True)
    model.save(args.model_out)
    print(f"[INFO] model saved to {args.model_out}")

    Path(args.plot_out).parent.mkdir(parents=True, exist_ok=True)
    n = np.arange(0, args.epochs)
    plt.style.use("ggplot")
    plt.figure()
    plt.plot(n, history.history["loss"], label="train_loss")
    plt.plot(n, history.history["val_loss"], label="val_loss")
    plt.plot(n, history.history["accuracy"], label="train_acc")
    plt.plot(n, history.history["val_accuracy"], label="val_acc")
    plt.title("Training loss and accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Loss / accuracy")
    plt.legend(loc="lower left")
    plt.savefig(args.plot_out)


if __name__ == "__main__":
    main()
