import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.preprocessing import LabelEncoder
from sklearn.calibration import calibration_curve

import tensorflow as tf
from tensorflow.keras import layers, models

# -------------------------
# CONFIG
# -------------------------
IMG_SIZE = 128
BATCH_SIZE = 32
EPOCHS = 10

OUT_DIR = "outputs/cnn"
os.makedirs(OUT_DIR, exist_ok=True)

# -------------------------
# LOAD CSVs
# -------------------------
train_df = pd.read_csv("outputs/train/train.csv")
test_df = pd.read_csv("outputs/test/test.csv")

train_df = train_df.dropna(subset=["ClassId"])
test_df = test_df.dropna(subset=["ClassId"])

# -------------------------
# LOAD IMAGES
# -------------------------
def load_images(df, folder):
    images = []
    labels = []

    for _, row in df.iterrows():
        path = os.path.join(folder, row["image"])
        img = cv2.imread(path)

        if img is None:
            continue

        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        img = img / 255.0

        images.append(img)
        labels.append(row["ClassId"])

    return np.array(images), np.array(labels)

print("Loading images...")
X_train, y_train = load_images(train_df, "data/train")
X_test, y_test = load_images(test_df, "data/test")

# -------------------------
# ENCODE LABELS
# -------------------------
le = LabelEncoder()
y_train_enc = le.fit_transform(y_train)
y_test_enc = le.transform(y_test)

NUM_CLASSES = len(le.classes_)

# -------------------------
# MODEL
# -------------------------
model = models.Sequential([
    layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3)),
    layers.Conv2D(32, (3,3), activation='relu'),
    layers.MaxPooling2D(),

    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D(),

    layers.Conv2D(128, (3,3), activation='relu'),
    layers.MaxPooling2D(),

    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dense(NUM_CLASSES, activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# -------------------------
# TRAIN
# -------------------------
history = model.fit(
    X_train, y_train_enc,
    validation_split=0.1,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE
)

# -------------------------
# SAVE HISTORY
# -------------------------
hist_df = pd.DataFrame(history.history)
hist_df.to_csv(f"{OUT_DIR}/training_history.csv", index=False)

# -------------------------
# TRAINING CURVES
# -------------------------
plt.plot(history.history["accuracy"], label="train")
plt.plot(history.history["val_accuracy"], label="val")
plt.title("Accuracy")
plt.legend()
plt.savefig(f"{OUT_DIR}/accuracy_curve.png")
plt.close()

plt.plot(history.history["loss"], label="train")
plt.plot(history.history["val_loss"], label="val")
plt.title("Loss")
plt.legend()
plt.savefig(f"{OUT_DIR}/loss_curve.png")
plt.close()

# -------------------------
# PREDICTIONS
# -------------------------
probs = model.predict(X_test)
preds_enc = np.argmax(probs, axis=1)
preds = le.inverse_transform(preds_enc)

acc = accuracy_score(y_test, preds)

# -------------------------
# SAVE CORE OUTPUTS
# -------------------------
with open(f"{OUT_DIR}/accuracy.txt", "w") as f:
    f.write(f"{acc:.4f}")

pred_df = pd.DataFrame({
    "true": y_test,
    "pred": preds,
    "confidence": np.max(probs, axis=1)
})

pred_df.to_csv(f"{OUT_DIR}/predictions.csv", index=False)

# save full probabilities
prob_df = pd.DataFrame(probs, columns=le.classes_)
prob_df.to_csv(f"{OUT_DIR}/probabilities.csv", index=False)

cm = confusion_matrix(y_test, preds, labels=le.classes_)

cm_df = pd.DataFrame(
    cm,
    index=le.classes_,
    columns=le.classes_
)
cm_df.to_csv(f"{OUT_DIR}/confusion_matrix.csv")

plt.hist(pred_df["confidence"], bins=30)
plt.title("Confidence Distribution")
plt.savefig(f"{OUT_DIR}/confidence_hist.png")
plt.close()

correct = pred_df["true"] == pred_df["pred"]

plt.hist(pred_df[correct]["confidence"], bins=30, alpha=0.7, label="correct")
plt.hist(pred_df[~correct]["confidence"], bins=30, alpha=0.7, label="wrong")
plt.legend()
plt.title("Confidence Correct vs Wrong")
plt.savefig(f"{OUT_DIR}/confidence_correct_vs_wrong.png")
plt.close()


def get_type(row):
    if row.get("type_scan", 0) == 1:
        return "Scan"
    if row.get("type_photo", 0) == 1:
        return "photograph"
    if row.get("type_pseudo", 0) == 1:
        return "pseudoscan"
    return "unknown"

# attach type info
test_df["type"] = test_df.apply(get_type, axis=1)
pred_df["type"] = test_df["type"]

type_results = []

for t in pred_df["type"].unique():
    mask = pred_df["type"] == t
    if mask.sum() == 0:
        continue

    acc_t = accuracy_score(
        pred_df["true"][mask],
        pred_df["pred"][mask]
    )

    type_results.append((t, acc_t, mask.sum()))

type_df = pd.DataFrame(
    type_results,
    columns=["type","accuracy","count"]
)

type_df.to_csv(f"{OUT_DIR}/type_performance.csv", index=False)

plt.figure()
plt.bar(type_df["type"], type_df["accuracy"])
plt.title("CNN Accuracy by Image Type")
plt.ylabel("Accuracy")
plt.savefig(f"{OUT_DIR}/type_performance.png")
plt.close()

prob_true, prob_pred = calibration_curve(
    correct, pred_df["confidence"], n_bins=10
)

plt.plot(prob_pred, prob_true)
plt.plot([0,1], [0,1], linestyle="--")
plt.title("Calibration Curve")
plt.savefig(f"{OUT_DIR}/calibration.png")
plt.close()

species_results = []

for sp in np.unique(y_test):
    mask = y_test == sp
    acc_sp = accuracy_score(y_test[mask], preds[mask])
    species_results.append((sp, acc_sp, mask.sum()))

pd.DataFrame(
    species_results,
    columns=["species","accuracy","count"]
).to_csv(f"{OUT_DIR}/species_performance.csv", index=False)

if "seg_quality" in test_df.columns:
    pred_df["seg_quality"] = test_df["seg_quality"]

    bins = pd.cut(pred_df["seg_quality"], bins=10)

    seg_perf = pred_df.groupby(bins, observed=True).apply(
        lambda x: accuracy_score(x["true"], x["pred"])
    ).reset_index(name="accuracy")

    seg_perf.to_csv(f"{OUT_DIR}/seg_quality_vs_acc.csv", index=False)

    plt.plot(seg_perf["accuracy"])
    plt.title("CNN Accuracy vs Segmentation Quality")
    plt.savefig(f"{OUT_DIR}/seg_quality_plot.png")
    plt.close()