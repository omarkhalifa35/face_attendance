"""Member 1 - load LFW, analyze, preprocess (resize/gray/normalize), split."""
import zipfile
from collections import defaultdict
from io import BytesIO

import cv2
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

from config import *

if not ZIP_PATH.exists():
    raise SystemExit(f"Dataset not found: {ZIP_PATH}\nPut the LFW zip there and rename it archive.zip")

z = zipfile.ZipFile(ZIP_PATH)
df = pd.read_csv(z.open("people.csv"))
print("Rows:", len(df), "| nulls:", df.isnull().sum().sum(), "| duplicates:", df.duplicated().sum())
df = df.drop_duplicates().dropna()

# ---- analysis: images per person
plt.figure(figsize=(10, 5))
plt.hist(df["images"], bins=20)
plt.xlabel("Number of Images"); plt.ylabel("Number of People"); plt.title("Images Distribution")
plt.savefig(REPORTS / "images_distribution.png", dpi=150); plt.close()

selected_people = df[df["images"] >= MIN_IMAGES]
print("Total people:", len(df), "| Selected people:", len(selected_people),
      "| Selected images:", selected_people["images"].sum())

# ---- collect files of selected people
by_person = defaultdict(list)
for f in z.namelist():
    if f.endswith(".jpg"):
        by_person[f.split("/")[-2]].append(f)
selected_files = [f for name in selected_people["name"] for f in by_person.get(name, [])]
print("Selected files:", len(selected_files))

# ---- preprocessing: resize -> grayscale -> normalize
gray_images = []
for f in selected_files:
    img = Image.open(BytesIO(z.read(f))).convert("RGB").resize(IMG_SIZE)
    gray_images.append(cv2.cvtColor(np.array(img), cv2.COLOR_RGB2GRAY))
gray_images = np.array(gray_images)
images_normalized = gray_images / 255.0
print("Images:", images_normalized.shape, "min/max:", images_normalized.min(), images_normalized.max())

# ---- sample images
shown = []
plt.figure(figsize=(15, 5))
for i, f in enumerate(selected_files):
    name = f.split("/")[-2]
    if name not in shown:
        shown.append(name)
        plt.subplot(2, 5, len(shown)); plt.imshow(gray_images[i], cmap="gray")
        plt.title(name, fontsize=8); plt.axis("off")
    if len(shown) == 10:
        break
plt.savefig(REPORTS / "sample_images.png", dpi=150); plt.close()

# ---- labels + split
labels, label_names = pd.factorize(pd.Series([f.split("/")[-2] for f in selected_files]))
X_train, X_test, y_train, y_test = train_test_split(
    images_normalized, labels, test_size=TEST_SIZE, random_state=SEED, stratify=labels)
print("Train:", X_train.shape, "Test:", X_test.shape, "| classes:", len(label_names))

np.save(ARTIFACTS / "X_train_images.npy", X_train)
np.save(ARTIFACTS / "X_test_images.npy", X_test)
np.save(ARTIFACTS / "y_train.npy", y_train)
np.save(ARTIFACTS / "y_test.npy", y_test)
joblib.dump(list(label_names), ARTIFACTS / "label_names.pkl")
print("Step 1 done.")
