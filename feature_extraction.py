import numpy as np
import joblib
from pathlib import Path
from skimage.feature import hog
from skimage.feature import local_binary_pattern
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA


ROOT = Path(__file__).resolve().parent

# HOG Feature Extraction
def extract_hog_features(images):

    hog_features = []

    for img in images:

        img = (img * 255).astype(np.uint8)

        features = hog(
            img,
            orientations=9,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2),
            block_norm='L2-Hys'
        )

        hog_features.append(features)

    return np.array(hog_features)


def extract_lbp_features(images):

    lbp_features = []

    for img in images:

        img = (img * 255).astype(np.uint8)

        lbp = local_binary_pattern(
            img,
            P=8,
            R=1,
            method='uniform'
        )

        lbp_hist, _ = np.histogram(
            lbp.ravel(),
            bins=np.arange(0, 11),
            range=(0, 10),
            density=True
        )

        lbp_features.append(lbp_hist)

    return np.array(lbp_features)


def main():
    data_path = ROOT / "data" / "preprocessed_data.npz"
    if not data_path.exists():
        raise FileNotFoundError(
            f"Preprocessed data not found: {data_path}. Run data_cleaning_preprocessing.py first."
        )

    with np.load(data_path) as data:
        X_train = data["X_train"]
        X_test = data["X_test"]
        y_train = data["y_train"]
        y_test = data["y_test"]
        class_names = data["class_names"] if "class_names" in data.files else None

    X_train_hog = extract_hog_features(X_train)
    X_test_hog = extract_hog_features(X_test)
    X_train_lbp = extract_lbp_features(X_train)
    X_test_lbp = extract_lbp_features(X_test)

    X_train_combined = np.concatenate([X_train_hog, X_train_lbp], axis=1)
    X_test_combined = np.concatenate([X_test_hog, X_test_lbp], axis=1)
    print("Combined features:", X_train_combined.shape, X_test_combined.shape)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_combined)
    X_test_scaled = scaler.transform(X_test_combined)

    pca = PCA(n_components=0.95, svd_solver="full")
    X_train_pca = pca.fit_transform(X_train_scaled)
    X_test_pca = pca.transform(X_test_scaled)
    print("PCA features:", X_train_pca.shape, X_test_pca.shape)
    print("PCA components:", pca.n_components_)
    print("Explained variance:", pca.explained_variance_ratio_.sum())

    data_dir = ROOT / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    save_values = {
        "X_train": X_train_pca,
        "X_test": X_test_pca,
        "y_train": y_train,
        "y_test": y_test,
    }
    if class_names is not None:
        save_values["class_names"] = class_names
    np.savez(data_dir / "features_data.npz", **save_values)
    joblib.dump(
        {"scaler": scaler, "pca": pca},
        data_dir / "feature_transformers.joblib",
    )
    print(f"Features and transformers saved in: {data_dir}")


if __name__ == "__main__":
    main()
