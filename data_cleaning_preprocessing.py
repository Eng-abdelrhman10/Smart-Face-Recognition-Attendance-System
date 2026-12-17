# Importing Required Libraries for Face Recognition Attendance System
import zipfile
import os
import numpy as np
import pandas as pd
import cv2
import matplotlib.pyplot as plt
import seaborn as sns

from PIL import Image
from io import BytesIO

from sklearn.model_selection import train_test_split

# # Loading and Extracting the LFW Dataset

ZIP_PATH =r"D:\projects\Machine_Learing_project\archive (3) (1).zip"

z = zipfile.ZipFile(ZIP_PATH)
z.extractall("lfw_dataset")
print("Total files:", len(z.namelist()))
print(z.namelist()[:10])
print('-------------------------------------')
print(os.path.exists("lfw_dataset"))

# Loading and Cleaning Dataset Metadata

df = pd.read_csv(z.open("people.csv"))
print("-------------------------------------")
print(df.isnull().sum().sum())
print("-------------------------------------")

print(df.duplicated().sum())
df =df.drop_duplicates()
df.duplicated().sum()
print("-------------------------------------")
print(df.isnull().sum().sum())

# Displaying Dataset Information
df.info()
print(df.shape)
print(df.sort_values("images", ascending=False).head())
df = df.dropna()
print(df.isnull().sum().sum())


# Selecting People with at Least 20 Images

selected_people = df[df["images"] >= 20]

print("Total people:", len(df))
print("Selected people:", len(selected_people))

# Listing Dataset Files
files = z.namelist()
print("Total files:", len(files))
for file in files[:20]:
    print(file)


# Selecting Images of Selected People

selected_files = []

for name in selected_people["name"]:

    person_files = [
        f for f in files
        if f"/{name}/" in f and f.endswith(".jpg")
    ]

    selected_files.extend(person_files)

print("Total selected images:", len(selected_files))


# Loading, Resizing, and Storing Images
images = []

for file in selected_files:
    img = Image.open(BytesIO(z.read(file)))
    img = img.resize((100, 100))
    images.append(np.array(img))

print("Images shape:", np.array(images).shape)

plt.imshow(images[0])
plt.axis("off")
plt.show()


# Loading and Displaying a Sample Image
img_path = files[0]
img = Image.open(BytesIO(z.read(img_path)))
plt.imshow(img)
plt.axis("off")
plt.show()


# Displaying Multiple Sample Images
plt.figure(figsize=(10, 10))
for i in range(4):
    img_path = files[i]
    img = Image.open(BytesIO(z.read(img_path)))
    plt.subplot(2, 2, i + 1)
    plt.imshow(img)
    print(img_path)
    print(img.size)
    plt.title(img_path.split("/")[-2])
    plt.axis("off")
plt.tight_layout()
plt.show()    


# Visualizing Image Distribution

plt.figure(figsize=(10, 5))

plt.hist(df["images"], bins=20)

plt.xlabel("Number of Images")
plt.ylabel("Number of People")
plt.title("Images Distribution")

plt.show()

# Converting Images to Grayscale
gray_images = []

for img in images:

    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    gray_images.append(gray)

gray_images = np.array(gray_images)

print("Gray Images Shape:", gray_images.shape)

print("Images shape:", np.array(images).shape)

plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.imshow(images[0])
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(gray_images[0], cmap="gray")
plt.title("Grayscale Image")
plt.axis("off")

plt.tight_layout()
plt.show()


# Normalizing Grayscale Images

images_normalized = gray_images / 255.0

print("Shape:", images_normalized.shape)
print("Min:", images_normalized.min())
print("Max:", images_normalized.max())

# Creating Labels for Images

labels = [file.split("/")[-2] for file in selected_files]

labels = pd.factorize(np.array(labels))[0]

print(labels.shape)
print(labels[:10])

# Splitting Data into Training and Testing Sets

X_train, X_test, y_train, y_test = train_test_split(
    images_normalized,
    labels,
    test_size=0.2,
    random_state=42,
    stratify=labels
)

print("X_train:", X_train.shape)
print("X_test:", X_test.shape)
print("y_train:", y_train.shape)
print("y_test:", y_test.shape)


# Displaying Sample Grayscale Images

plt.figure(figsize=(12, 5))

for i in range(10):
    plt.subplot(2, 5, i + 1)

    plt.imshow(X_train[i], cmap="gray")

    plt.title(f"Label: {y_train[i]}")

    plt.axis("off")

plt.tight_layout()
plt.show()


# Saving Preprocessed Data

np.savez(
    "data/preprocessed_data.npz",
    X_train=X_train,
    X_test=X_test,
    y_train=y_train,
    y_test=y_test
)

print("Preprocessed data saved successfully!")