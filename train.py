"""Train the model. Expects dataset/yes and dataset/no folders."""
import json
import os

import cv2
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from preprocess import preprocess_image

X, y = [], []
for folder, label in (("yes", 1), ("no", 0)):
    path = os.path.join("dataset", folder)
    for name in sorted(os.listdir(path)):
        image = cv2.imread(os.path.join(path, name))
        if image is None:
            continue
        X.append(preprocess_image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)))
        y.append(label)
X, y = np.array(X, dtype=np.float32), np.array(y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y)

augment = ImageDataGenerator(
    rotation_range=15, width_shift_range=0.05, height_shift_range=0.05,
    zoom_range=0.10, horizontal_flip=True, fill_mode="nearest")

base = MobileNetV2(weights="imagenet", include_top=False, input_shape=(224, 224, 3))
base.trainable = False
x = GlobalAveragePooling2D()(base.output)
x = Dropout(0.3)(x)
output = Dense(1, activation="sigmoid")(x)
model = Model(base.input, output)
model.compile(optimizer=Adam(0.001), loss="binary_crossentropy", metrics=["accuracy"])

history = model.fit(
    augment.flow(X_train, y_train, batch_size=16),
    validation_data=(X_test, y_test), epochs=10,
    callbacks=[EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)])

y_pred = (model.predict(X_test) > 0.5).astype(int)
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred, target_names=["Healthy", "Tumor"]))

r = classification_report(y_test, y_pred, target_names=["Healthy", "Tumor"], output_dict=True)
metrics = {
    "samples": len(y_test),
    "summary": {name: f"{value * 100:.2f}" for name, value in (
        ("Accuracy", r["accuracy"]), ("Precision", r["Tumor"]["precision"]),
        ("Recall", r["Tumor"]["recall"]), ("F1-Score", r["Tumor"]["f1-score"]))},
    "matrix": confusion_matrix(y_test, y_pred).tolist(),
    "report": [[c, f'{r[c]["precision"]:.2f}', f'{r[c]["recall"]:.2f}',
                f'{r[c]["f1-score"]:.2f}', int(r[c]["support"])] for c in ("Healthy", "Tumor")],
    "history": {k: [float(v) for v in vals] for k, vals in history.history.items()},
}

os.makedirs("model", exist_ok=True)
model.save("model/brain_tumor_model.keras")
with open("model/metrics.json", "w") as f:
    json.dump(metrics, f)
