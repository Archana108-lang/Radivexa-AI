import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from PIL import Image
from tqdm import tqdm

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    multilabel_confusion_matrix,
    roc_auc_score
)

from engine import build, transform, LABELS

ROOT = Path(__file__).resolve().parent

parser = argparse.ArgumentParser()

parser.add_argument(
    "kind",
    choices=["mri", "xray"]
)

parser.add_argument("csv")

args = parser.parse_args()

kind = args.kind
labels = LABELS[kind]

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Load testing dataset
df = pd.read_csv(ROOT / args.csv)

# Load trained model
model, _ = build(kind)

model_path = ROOT / "models" / f"{kind}.pt"

model.load_state_dict(
    torch.load(
        model_path,
        map_location=device,
        weights_only=True
    )
)

model.to(device)
model.eval()

actual = []
predicted = []
probabilities = []

print("\nRadivexa AI - Model Evaluation")
print("--------------------------------")
print("Model:", kind.upper())
print("Testing images:", len(df))
print("Device:", device)

# Evaluate testing images
with torch.inference_mode():

    for _, row in tqdm(
        df.iterrows(),
        total=len(df),
        desc="Evaluating"
    ):

        image_path = ROOT / row["image"]

        with Image.open(image_path) as image:
            image = image.convert("RGB")

        x = transform(image).unsqueeze(0)
        x = x.to(device)

        logits = model(x)

        y = row[labels].to_numpy(
            dtype=float
        )

        if kind == "mri":

            scores = torch.softmax(
                logits, dim=1
            )[0].cpu().numpy()

            prediction = int(scores.argmax())

            actual.append(int(y.argmax()))
            predicted.append(prediction)

        else:

            scores = torch.sigmoid(
                logits
            )[0].cpu().numpy()

            prediction = (
                scores >= 0.5
            ).astype(int)

            actual.append(y.astype(int))
            predicted.append(prediction)

        probabilities.append(scores)

actual = np.array(actual)
predicted = np.array(predicted)
probabilities = np.array(probabilities)

print("\n========== EVALUATION RESULTS ==========")

if kind == "mri":

    print(
        "Accuracy:",
        round(
            accuracy_score(actual, predicted) * 100,
            2
        ),
        "%"
    )

    print("\nClassification Report:\n")

    print(classification_report(
        actual,
        predicted,
        labels=list(range(len(labels))),
        target_names=labels,
        zero_division=0
    ))

    print("\nConfusion Matrix:\n")

    print(confusion_matrix(
        actual,
        predicted,
        labels=list(range(len(labels)))
    ))

else:

    print(
        "Exact Match Accuracy:",
        round(
            accuracy_score(actual, predicted) * 100,
            2
        ),
        "%"
    )

    print("\nClassification Report:\n")

    print(classification_report(
        actual,
        predicted,
        target_names=labels,
        zero_division=0
    ))

    print("\nDisease-wise AUROC:")

    for i, label in enumerate(labels):

        if len(np.unique(actual[:, i])) < 2:

            print(label, ": Not available")
            continue

        auc = roc_auc_score(
            actual[:, i],
            probabilities[:, i]
        )

        print(label, ":", round(auc, 4))

    matrices = multilabel_confusion_matrix(
        actual,
        predicted
    )

    for label, matrix in zip(labels, matrices):

        print("\n", label)
        print(matrix)

print("\nEvaluation completed!")