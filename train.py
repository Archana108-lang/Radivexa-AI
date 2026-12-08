import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from PIL import Image
from tqdm import tqdm

from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from sklearn.model_selection import (
    train_test_split,
    GroupShuffleSplit
)

from engine import build, transform, LABELS, ROOT


# Reproducibility
torch.manual_seed(42)
np.random.seed(42)


# Training image augmentation
train_transform = transforms.Compose([

    transforms.Resize((224, 224)),

    transforms.RandomRotation(7),

    transforms.RandomAffine(
        degrees=0,
        translate=(0.03, 0.03)
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])


# Medical image dataset
class Images(Dataset):

    def __init__(self, dataframe, kind, training=False):

        self.rows = dataframe.reset_index(drop=True)
        self.kind = kind

        self.transform = (
            train_transform if training else transform
        )

    def __len__(self):

        return len(self.rows)

    def __getitem__(self, index):

        row = self.rows.iloc[index]

        image_path = ROOT / row["image"]

        with Image.open(image_path) as image:

            image = image.convert("RGB")
            x = self.transform(image)

        y = torch.tensor(
            row[LABELS[self.kind]].to_numpy(
                dtype=np.float32
            ),
            dtype=torch.float32
        )

        if self.kind == "mri":
            return x, y.argmax()

        return x, y


# Validation dataset preparation
def split_dataset(df, kind):

    if kind == "mri":

        classes = df[LABELS[kind]].to_numpy().argmax(1)

        return train_test_split(
            df,
            test_size=0.2,
            random_state=42,
            stratify=classes
        )

    # Recover patient IDs from original X-ray annotations
    annotation_files = list(
        (ROOT / "datasets" / "xray").rglob(
            "sample_labels.csv"
        )
    )

    if not annotation_files:
        raise FileNotFoundError(
            "X-ray patient annotations not found."
        )

    annotations = pd.read_csv(annotation_files[0])

    patient_map = annotations.set_index(
        "Image Index"
    )["Patient ID"]

    groups = df["image"].map(
        lambda path: Path(path).name
    ).map(patient_map)

    if groups.isna().any():
        raise ValueError("Some patient IDs are missing.")

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.2,
        random_state=42
    )

    train_idx, val_idx = next(
        splitter.split(df, groups=groups)
    )

    return df.iloc[train_idx], df.iloc[val_idx]


# Main training program
if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "kind",
        choices=["mri", "xray"]
    )

    parser.add_argument("csv")

    parser.add_argument(
        "--epochs",
        type=int,
        default=5
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=8
    )

    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1:
        parser.error("Epochs and batch size must be positive.")

    kind = args.kind

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("\nRadivexa AI - Transfer Learning")
    print("--------------------------------")
    print("Scan type:", kind.upper())
    print("Device:", device)
    print("Epochs:", args.epochs)

    # Load dataset
    csv_path = ROOT / args.csv

    if not csv_path.exists():
        raise FileNotFoundError(csv_path)

    df = pd.read_csv(csv_path)

    required = ["image"] + LABELS[kind]

    if not set(required).issubset(df.columns):
        raise ValueError("Required CSV columns are missing.")

    if df.empty:
        raise ValueError("Dataset is empty.")

    values = df[LABELS[kind]].to_numpy(dtype=float)

    if not np.isin(values, [0, 1]).all():
        raise ValueError("Labels must be zero or one.")

    if kind == "mri" and not (values.sum(1) == 1).all():
        raise ValueError("MRI requires exactly one class.")

    train_df, val_df = split_dataset(df, kind)

    print("Total available images:", len(df))
    print("Training images:", len(train_df))
    print("Validation images:", len(val_df))

    # Create datasets
    train_dataset = Images(
        train_df,
        kind,
        training=True
    )

    val_dataset = Images(
        val_df,
        kind,
        training=False
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0
    )

    # Load pretrained model
    print("\nLoading pretrained model...")

    model, _ = build(
        kind,
        pretrained=True
    )

    model.to(device)

    # Train only unfrozen parameters
    optimizer = torch.optim.Adam(
        filter(
            lambda p: p.requires_grad,
            model.parameters()
        ),
        lr=0.001
    )

    # Calculate class weights
    counts = train_df[LABELS[kind]].sum().to_numpy(
        dtype=np.float32
    )

    if np.any(counts == 0):
        raise ValueError(
            "At least one class has no positive training examples."
        )

    if kind == "xray":

        negative = len(train_df) - counts

        weights = negative / counts

        # Limit extreme class weights
        weights = np.clip(weights, 1, 20)

        pos_weights = torch.tensor(
            weights,
            dtype=torch.float32,
            device=device
        )

        loss_function = torch.nn.BCEWithLogitsLoss(
            pos_weight=pos_weights
        )

    else:

        weights = len(train_df) / (
            len(LABELS[kind]) * counts
        )

        class_weights = torch.tensor(
            weights,
            dtype=torch.float32,
            device=device
        )

        loss_function = torch.nn.CrossEntropyLoss(
            weight=class_weights
        )

    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=1
    )

    # Best model saving
    model_folder = ROOT / "models"

    model_folder.mkdir(
        parents=True,
        exist_ok=True
    )

    model_path = model_folder / f"{kind}.pt"

    best_loss = float("inf")
    patience = 3
    waiting = 0

    history = []

    print("\nTraining started...\n")

    for epoch in range(args.epochs):

        # Keep frozen feature layers in evaluation mode
        model.eval()

        if kind == "xray":
            model.fc.train()
        else:
            model.classifier[-1].train()

        train_loss = 0

        for images, labels in tqdm(
            train_loader,
            desc=f"Training {epoch + 1}/{args.epochs}"
        ):

            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            predictions = model(images)

            loss = loss_function(
                predictions,
                labels
            )

            loss.backward()
            optimizer.step()

            train_loss += loss.item() * images.size(0)

        train_loss /= len(train_dataset)

        # Validation
        model.eval()

        val_loss = 0

        with torch.inference_mode():

            for images, labels in tqdm(
                val_loader,
                desc="Validation"
            ):

                images = images.to(device)
                labels = labels.to(device)

                predictions = model(images)

                loss = loss_function(
                    predictions,
                    labels
                )

                val_loss += loss.item() * images.size(0)

        val_loss /= len(val_dataset)

        scheduler.step(val_loss)

        print(
            f"\nEpoch {epoch + 1}/{args.epochs}"
            f" | Train Loss: {train_loss:.4f}"
            f" | Validation Loss: {val_loss:.4f}"
        )

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "validation_loss": val_loss
        })

        # Save the best model
        if val_loss < best_loss:

            best_loss = val_loss

            torch.save(
                model.state_dict(),
                model_path
            )

            waiting = 0

            print("Best model saved!")

        else:

            waiting += 1

        # Early stopping
        if waiting >= patience:

            print("Early stopping activated.")
            break

    # Save training history
    history_path = ROOT / f"training_history_{kind}.csv"

    pd.DataFrame(history).to_csv(
        history_path,
        index=False
    )

    print("\nTraining completed successfully!")
    print("Best validation loss:", best_loss)
    print("Model saved at:", model_path)
    print("Training history:", history_path)