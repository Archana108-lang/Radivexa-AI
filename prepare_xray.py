from pathlib import Path
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "datasets" / "xray"

LABELS = [
    "Atelectasis",
    "Cardiomegaly",
    "Edema",
    "Effusion",
    "Pneumonia",
    "Pneumothorax"
]

# Find original annotation CSV
csv_files = list(DATASET.rglob("sample_labels.csv"))

if not csv_files:
    raise FileNotFoundError("sample_labels.csv not found")

df = pd.read_csv(csv_files[0])

print("Original records:", len(df))

# Validate annotation columns
required = ["Image Index", "Finding Labels", "Patient ID"]

for column in required:
    if column not in df.columns:
        raise ValueError(f"Missing column: {column}")

# Find all available X-ray images
image_paths = {}

for path in DATASET.rglob("*"):
    if path.suffix.lower() in [".png", ".jpg", ".jpeg"]:
        image_paths[path.name] = path

print("Images found:", len(image_paths))

# Prepare dataset records
records = []

for _, row in df.iterrows():

    image_name = row["Image Index"]

    if image_name not in image_paths:
        continue

    findings = str(row["Finding Labels"]).split("|")

    record = {
        "image": image_paths[image_name]
        .relative_to(ROOT).as_posix(),

        "patient_id": row["Patient ID"]
    }

    for label in LABELS:
        record[label] = int(label in findings)

    records.append(record)

dataset = pd.DataFrame(records)

if dataset.empty:
    raise ValueError("No matching X-ray images found")

# Split by patient to prevent data leakage
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=42
)

train_index, test_index = next(
    splitter.split(
        dataset,
        groups=dataset["patient_id"]
    )
)

train = dataset.iloc[train_index].copy()
test = dataset.iloc[test_index].copy()

# Remove patient ID from training CSV
train = train.drop(columns=["patient_id"])
test = test.drop(columns=["patient_id"])

# Save CSV files
train.to_csv(ROOT / "train_xray.csv", index=False)
test.to_csv(ROOT / "test_xray.csv", index=False)

print("\nDataset preparation completed!")
print("Total matched images:", len(dataset))
print("Training images:", len(train))
print("Testing images:", len(test))

print("\nTraining disease distribution:")
print(train[LABELS].sum())

print("\nTesting disease distribution:")
print(test[LABELS].sum())

print("\nCreated train_xray.csv")
print("Created test_xray.csv")