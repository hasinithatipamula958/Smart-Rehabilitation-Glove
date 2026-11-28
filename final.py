from pathlib import Path
import csv
import copy
import random
import time
from collections import Counter

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models import resnet18, ResNet18_Weights
from PIL import Image

# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE = Path(__file__).resolve().parent
CSV_FILE = BASE / "labels_split_fresh.csv"
IMAGE_DIR = BASE / "objects_rebuilt_v2"
MODEL_FILE = BASE / "best_resnet18_v6.pth"

IMAGE_SIZE = 160
BATCH_SIZE = 32
EPOCHS = 15
PATIENCE = 5

DEVICE = torch.device("cpu")

CLASS_NAMES = [
    "Large Diameter",
    "Palmar Pinch",
    "Precision Sphere",
    "Precision Disk",
    "Parallel Extension"
]

random.seed(42)
torch.manual_seed(42)

# ==========================================
# 2. LOAD DATASET
# ==========================================

with open(CSV_FILE, newline="", encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))

required = {"image_name", "class_id", "split"}

if not rows or not required.issubset(rows[0]):
    raise ValueError("CSV columns are incorrect.")

def is_original(row):
    name = Path(row["image_name"]).stem
    digits = "".join(c for c in name if c.isdigit())
    return bool(digits) and 1 <= int(digits) <= 885

rows = [r for r in rows if is_original(r)]

train_rows = [
    r for r in rows if r["split"].strip().lower() == "train"
]

val_rows = [
    r for r in rows
    if r["split"].strip().lower() in ("val", "validation")
]

print("Training images:", len(train_rows))
print("Validation images:", len(val_rows))

if not train_rows or not val_rows:
    raise ValueError("Training or validation dataset is empty.")

# Check image paths
missing = [
    r["image_name"] for r in train_rows + val_rows
    if not (IMAGE_DIR / r["image_name"]).is_file()
]

if missing:
    raise FileNotFoundError(
        f"{len(missing)} images are missing. Example: {missing[:5]}"
    )

# ==========================================
# 3. DATA AUGMENTATION
# ==========================================

train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=8),
    transforms.ColorJitter(
        brightness=0.10,
        contrast=0.10
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

val_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

# ==========================================
# 4. DATASET CLASS
# ==========================================

class GraspDataset(Dataset):

    def __init__(self, records, transform):
        self.records = records
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):

        row = self.records[index]

        image_path = IMAGE_DIR / row["image_name"]

        with Image.open(image_path) as img:
            image = img.convert("RGB")

        image = self.transform(image)
        label = int(row["class_id"])

        if not 0 <= label < 5:
            raise ValueError(f"Invalid class ID: {label}")

        return image, label


train_dataset = GraspDataset(train_rows, train_transform)
val_dataset = GraspDataset(val_rows, val_transform)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

# ==========================================
# 5. CLASS WEIGHTS
# ==========================================

counts = Counter(int(r["class_id"]) for r in train_rows)

print("\nTraining class distribution:")

for i, name in enumerate(CLASS_NAMES):
    print(name, ":", counts.get(i, 0))

if any(counts.get(i, 0) == 0 for i in range(5)):
    raise ValueError("At least one class is missing from training.")

weights = torch.tensor(
    [
        (len(train_rows) / (5 * counts[i])) ** 0.5
        for i in range(5)
    ],
    dtype=torch.float32
)

# ==========================================
# 6. RESNET18 MODEL
# ==========================================

print("\nLoading pretrained ResNet18...")

model = resnet18(weights=ResNet18_Weights.DEFAULT)

# Freeze initial layers
for parameter in model.parameters():
    parameter.requires_grad = False

# Fine-tune deeper layers
for parameter in model.layer3.parameters():
    parameter.requires_grad = True

for parameter in model.layer4.parameters():
    parameter.requires_grad = True

# Replace final classification layer
model.fc = nn.Sequential(
    nn.Dropout(0.35),
    nn.Linear(model.fc.in_features, 5)
)

model = model.to(DEVICE)

# ==========================================
# 7. LOSS AND OPTIMIZER
# ==========================================

criterion = nn.CrossEntropyLoss(weight=weights.to(DEVICE))

optimizer = torch.optim.AdamW(
    [
        {"params": model.layer3.parameters(), "lr": 0.00001},
        {"params": model.layer4.parameters(), "lr": 0.00005},
        {"params": model.fc.parameters(), "lr": 0.0005}
    ],
    weight_decay=0.0005
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=2
)

# ==========================================
# 8. TRAINING
# ==========================================

best_accuracy = 0
best_weights = copy.deepcopy(model.state_dict())
wait = 0

print("\nStarting ResNet18 V6 training...\n")

for epoch in range(EPOCHS):

    start = time.time()

    model.train()

    train_correct = 0
    train_total = 0
    train_loss = 0

    for images, labels in train_loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        train_loss += loss.item() * labels.size(0)

        train_correct += (
            outputs.argmax(1) == labels
        ).sum().item()

        train_total += labels.size(0)

    train_accuracy = 100 * train_correct / train_total
    train_loss = train_loss / train_total

    # ---------------- VALIDATION ----------------

    model.eval()

    val_correct = 0
    val_total = 0
    val_loss = 0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)

            val_loss += loss.item() * labels.size(0)

            val_correct += (
                outputs.argmax(1) == labels
            ).sum().item()

            val_total += labels.size(0)

    if val_total == 0:
        raise ValueError("Validation dataset is empty.")

    val_accuracy = 100 * val_correct / val_total
    val_loss = val_loss / val_total

    scheduler.step(val_loss)

    print(
        f"Epoch [{epoch+1}/{EPOCHS}] "
        f"Train Loss: {train_loss:.4f} "
        f"Train Acc: {train_accuracy:.2f}% "
        f"Val Loss: {val_loss:.4f} "
        f"Val Acc: {val_accuracy:.2f}% "
        f"Time: {time.time()-start:.1f}s"
    )

    # Save best model
    if val_accuracy > best_accuracy:

        best_accuracy = val_accuracy
        best_weights = copy.deepcopy(model.state_dict())

        torch.save({
            "model_state_dict": best_weights,
            "best_accuracy": best_accuracy,
            "class_names": CLASS_NAMES
        }, MODEL_FILE)

        wait = 0
        print("Best model saved!")

    else:
        wait += 1

    if wait >= PATIENCE:
        print("\nEarly stopping.")
        break

# ==========================================
# 9. FINAL RESULTS
# ==========================================

model.load_state_dict(best_weights)

print("\n========== RESNET18 V6 RESULTS ==========")
print(f"Best Validation Accuracy: {best_accuracy:.2f}%")
print("Saved model:", MODEL_FILE)
print("Training completed!")