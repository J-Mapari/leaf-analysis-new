import os
import itertools
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")

from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.preprocessing import StandardScaler

OUT_DIR = "outputs/final"
os.makedirs(OUT_DIR, exist_ok=True)

train_df = pd.read_csv("outputs/train/train.csv").fillna(0)
test_df = pd.read_csv("outputs/test/test.csv").fillna(0)

print("Classes:", train_df["ClassId"].nunique())

def get_type(row):
    if row.get("type_scan", 0): return "Scan"
    if row.get("type_photo", 0): return "photograph"
    if row.get("type_pseudo", 0): return "pseudoscan"
    return "unknown"

train_df["type"] = train_df.apply(get_type, axis=1)
test_df["type"] = test_df.apply(get_type, axis=1)

meta_cols = ["Latitude", "Longitude", "month_sin", "month_cos"]

exclude = ["image","ClassId","type","seg_mode",
           "type_scan","type_photo","type_pseudo",
           "seg_failed","seg_quality"]

vision = [c for c in train_df.columns if c not in exclude + meta_cols]

base_groups = {
    "colour": [c for c in vision if "mean" in c or "std" in c],
    "edges": [c for c in vision if "edge" in c],
    "texture": [c for c in vision if "contrast" in c or "lbp" in c],
    "venation": [c for c in vision if "vein" in c],
    "shape": [c for c in vision if "hu_" in c or "area" in c],
    "metadata": meta_cols
}

group_names = list(base_groups.keys())

counts = train_df["ClassId"].value_counts().sort_values(ascending=False)

counts.reset_index().rename(
    columns={"index":"ClassId","ClassId":"count"}
).to_csv(f"{OUT_DIR}/class_distribution.csv", index=False)

plt.hist(counts, bins=30)
plt.title("Class Distribution")
plt.savefig(f"{OUT_DIR}/class_distribution_hist.png")
plt.close()

def train_eval(cols):
    scaler = StandardScaler()

    X_train = scaler.fit_transform(train_df[cols])
    X_test = scaler.transform(test_df[cols])

    model = ExtraTreesClassifier(
        n_estimators=80,
        n_jobs=-1,
        random_state=42
    )
    model.fit(X_train, train_df["ClassId"])

    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)

    return preds, probs, model

results = []
per_type_results = []

for r in range(1, len(group_names)+1):
    for combo in itertools.combinations(group_names, r):
        if set(combo) == set(group_names):
            pred_df.to_csv(f"{OUT_DIR}/preds_combined.csv", index=False)
        combo_name = "+".join(combo)

        cols = []
        for g in combo:
            cols += base_groups[g]
        cols = list(set(cols))

        if len(cols) == 0:
            continue

        print("Running:", combo_name)

        preds, probs, model = train_eval(cols)

        pred_df = pd.DataFrame({
            "true": test_df["ClassId"],
            "pred": preds,
            "confidence": probs.max(axis=1),
            "seg_quality": test_df["seg_quality"],
            "type": test_df["type"]
        })
        pred_df.to_csv(f"{OUT_DIR}/preds_{combo_name}.csv", index=False)

        fi = pd.DataFrame({
            "feature": cols,
            "importance": model.feature_importances_
        }).sort_values(by="importance", ascending=False)

        fi.to_csv(f"{OUT_DIR}/fi_{combo_name}.csv", index=False)

        plt.figure()
        fi.head(15).plot(x="feature", y="importance", kind="barh")
        plt.gca().invert_yaxis()
        plt.savefig(f"{OUT_DIR}/fi_{combo_name}.png")
        plt.close()

        plt.hist(pred_df["confidence"], bins=30)
        plt.title(combo_name)
        plt.savefig(f"{OUT_DIR}/confidence_{combo_name}.png")
        plt.close()

        correct = pred_df["true"] == pred_df["pred"]

        plt.hist(pred_df[correct]["confidence"], bins=30, alpha=0.7)
        plt.hist(pred_df[~correct]["confidence"], bins=30, alpha=0.7)
        plt.savefig(f"{OUT_DIR}/confidence_correct_{combo_name}.png")
        plt.close()

        acc = accuracy_score(test_df["ClassId"], preds)
        results.append((combo_name, acc))

        for t in test_df["type"].unique():
            mask = test_df["type"] == t
            if mask.sum() == 0:
                continue

            acc_t = accuracy_score(test_df["ClassId"][mask], preds[mask])
            per_type_results.append((combo_name, t, acc_t))

combo_df = pd.DataFrame(results, columns=["combo","accuracy"])
combo_df.to_csv(f"{OUT_DIR}/feature_combinations.csv", index=False)

combo_type_df = pd.DataFrame(
    per_type_results,
    columns=["combo","type","accuracy"]
)
combo_type_df.to_csv(f"{OUT_DIR}/feature_combinations_per_type.csv", index=False)

top = combo_df.sort_values("accuracy", ascending=False).head(15)

top.to_csv(f"{OUT_DIR}/top_combinations_overall.csv", index=False)

plt.figure()
plt.barh(top["combo"], top["accuracy"])
plt.gca().invert_yaxis()
plt.savefig(f"{OUT_DIR}/top_combinations_overall.png")
plt.close()


for t in combo_type_df["type"].unique():

    sub = combo_type_df[combo_type_df["type"] == t] \
        .sort_values("accuracy", ascending=False).head(10)

    sub.to_csv(f"{OUT_DIR}/top_combinations_{t}.csv", index=False)

    plt.figure()
    plt.barh(sub["combo"], sub["accuracy"])
    plt.gca().invert_yaxis()
    plt.savefig(f"{OUT_DIR}/top_combinations_{t}.png")
    plt.close()

combined = pd.read_csv(f"{OUT_DIR}/preds_combined.csv")

bins = pd.cut(combined["seg_quality"], bins=10)

seg_perf = combined.groupby(bins, observed=True).apply(
    lambda x: accuracy_score(x["true"], x["pred"])
).reset_index(name="accuracy")

seg_perf.to_csv(f"{OUT_DIR}/seg_quality_vs_acc.csv", index=False)

plt.plot(seg_perf["accuracy"])
plt.savefig(f"{OUT_DIR}/seg_quality_plot.png")
plt.close()

type_seg = test_df.groupby("type")["seg_quality"].mean().reset_index()
type_seg.to_csv(f"{OUT_DIR}/seg_quality_by_type.csv", index=False)

plt.bar(type_seg["type"], type_seg["seg_quality"])
plt.savefig(f"{OUT_DIR}/seg_quality_by_type.png")
plt.close()

threshold = test_df["seg_quality"].median()

low = test_df["seg_quality"] <= threshold
high = test_df["seg_quality"] > threshold

robust = []

for combo in combo_df["combo"]:
    preds = pd.read_csv(f"{OUT_DIR}/preds_{combo}.csv")["pred"]

    acc_low = accuracy_score(test_df["ClassId"][low], preds[low])
    acc_high = accuracy_score(test_df["ClassId"][high], preds[high])

    robust.append((combo, acc_low, acc_high, acc_high - acc_low))

robust_df = pd.DataFrame(
    robust,
    columns=["combo","low","high","drop"]
)

robust_df.to_csv(f"{OUT_DIR}/feature_robustness.csv", index=False)

plt.barh(robust_df["combo"], robust_df["drop"])
plt.savefig(f"{OUT_DIR}/feature_robustness.png")
plt.close()