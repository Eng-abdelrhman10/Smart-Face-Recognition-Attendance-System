"""Prepare the selected LFW identities for the HOG/LBP pipeline."""

import argparse
from io import BytesIO
from pathlib import Path, PurePosixPath
import zipfile

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parent
DEFAULT_ZIP_PATH = ROOT / "archive (3) (1).zip"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--zip-path",
        type=Path,
        default=DEFAULT_ZIP_PATH,
        help="Path to the downloaded LFW zip file (default: project folder).",
    )
    parser.add_argument(
        "--show-plots",
        action="store_true",
        help="Also open the generated charts after saving them.",
    )
    args = parser.parse_args()

    if not args.zip_path.is_file():
        parser.error(
            f"Dataset zip not found: {args.zip_path}. Download LFW or pass --zip-path."
        )

    data_dir = ROOT / "data"
    reports_dir = ROOT / "reports"
    data_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(args.zip_path) as archive:
        archive_files = archive.namelist()
        people_csv = next(
            (path for path in archive_files if PurePosixPath(path).name == "people.csv"),
            None,
        )
        if people_csv is None:
            raise FileNotFoundError("The zip archive does not contain people.csv.")

        people = pd.read_csv(archive.open(people_csv)).drop_duplicates().dropna(
            subset=["name", "images"]
        )
        selected_people = people[people["images"] >= 20].copy()
        selected_names = set(selected_people["name"].astype(str))

        files_by_person = {name: [] for name in selected_names}
        for member in archive_files:
            path = PurePosixPath(member)
            if path.suffix.lower() != ".jpg" or len(path.parts) < 2:
                continue
            person_name = path.parent.name
            if person_name in selected_names:
                files_by_person[person_name].append(member)

        selected_files = []
        labels_by_file = []
        for person_name in selected_people["name"].astype(str):
            for member in sorted(files_by_person.get(person_name, [])):
                selected_files.append(member)
                labels_by_file.append(person_name)

        if not selected_files:
            raise ValueError(
                "No images matched the selected identities. Check the dataset zip layout."
            )

        images = []
        for member in selected_files:
            with Image.open(BytesIO(archive.read(member))) as source:
                rgb = np.asarray(source.convert("RGB").resize((100, 100)))
            images.append(rgb)

    images = np.asarray(images, dtype=np.uint8)
    gray_images = np.asarray(
        [cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) for image in images],
        dtype=np.uint8,
    )
    images_normalized = gray_images.astype(np.float32) / 255.0
    labels, class_names = pd.factorize(np.asarray(labels_by_file))

    print(f"Selected people: {len(class_names)}")
    print(f"Selected images: {len(images)}")
    print(f"Image shape: {images.shape[1:]} RGB; grayscale shape: {gray_images.shape[1:]}")
    print(f"Normalized range: {images_normalized.min():.3f} to {images_normalized.max():.3f}")

    X_train, X_test, y_train, y_test = train_test_split(
        images_normalized,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels,
    )

    np.savez(
        data_dir / "preprocessed_data.npz",
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        class_names=class_names,
    )

    fig, axes = plt.subplots(2, 5, figsize=(12, 5))
    for index, ax in enumerate(axes.flat):
        if index < len(X_train):
            ax.imshow(X_train[index], cmap="gray", vmin=0, vmax=1)
            ax.set_title(str(class_names[y_train[index]]), fontsize=8)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(reports_dir / "preprocessed_samples.png", dpi=150)
    if args.show_plots:
        plt.show()
    plt.close(fig)

    image_counts = pd.Series(labels_by_file).value_counts()
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(image_counts.to_numpy(), bins=20)
    ax.set(xlabel="Images per selected identity", ylabel="Number of identities")
    ax.set_title("Selected LFW image distribution")
    fig.tight_layout()
    fig.savefig(reports_dir / "image_distribution.png", dpi=150)
    if args.show_plots:
        plt.show()
    plt.close(fig)

    print(f"Preprocessed data saved to: {data_dir / 'preprocessed_data.npz'}")
    print(f"Charts saved to: {reports_dir}")


if __name__ == "__main__":
    main()
