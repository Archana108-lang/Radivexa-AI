
import csv
from pathlib import Path

# Main project directory
ROOT = Path(__file__).resolve().parent

# MRI dataset directory
DATASET = ROOT / "datasets" / "mri"

# Required model labels
LABELS = [
    "Glioma",
    "Meningioma",
    "Pituitary tumor",
    "No tumor"
]

# Map dataset folders to model labels
CLASSES = {
    "glioma": "Glioma",
    "meningioma": "Meningioma",
    "pituitary": "Pituitary tumor",
    "notumor": "No tumor"
}

# Supported image formats
EXTENSIONS = [".jpg", ".jpeg", ".png"]


def generate_csv(folder_name, csv_name):

    dataset_path = DATASET / folder_name
    csv_path = ROOT / csv_name

    rows = []

    for folder, label in CLASSES.items():

        class_path = dataset_path / folder

        if not class_path.exists():
            raise FileNotFoundError(
                f"Folder not found: {class_path}"
            )

        count = 0

        for image in sorted(class_path.rglob("*")):

            if not image.is_file():
                continue

            if image.suffix.lower() not in EXTENSIONS:
                continue

            # Store relative image path
            row = {
                "image": image.relative_to(ROOT).as_posix()
            }

            # Assign labels
            for name in LABELS:

                if name == label:
                    row[name] = 1
                else:
                    row[name] = 0

            rows.append(row)
            count += 1

        print(f"{label}: {count} images")

        if count == 0:
            raise ValueError(f"No images found in {class_path}")

    # Create CSV file
    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=["image"] + LABELS
        )

        writer.writeheader()
        writer.writerows(rows)

    print(f"\nCreated: {csv_name}")
    print(f"Total images: {len(rows)}")


# Generate training CSV
print("\nPreparing MRI training dataset...")
generate_csv("Training", "train_mri.csv")

# Generate testing CSV
print("\nPreparing MRI testing dataset...")
generate_csv("Testing", "test_mri.csv")

print("\nDataset preparation completed!")
