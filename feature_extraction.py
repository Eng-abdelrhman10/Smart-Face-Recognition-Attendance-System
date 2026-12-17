import numpy as np
import joblib
from skimage.feature import hog
from skimage.feature import local_binary_pattern
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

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


# Extracting HOG Features
data = np.load("data/preprocessed_data.npz")

X_train = data["X_train"]
X_test = data["X_test"]

y_train = data["y_train"]
y_test = data["y_test"]
X_train_hog = extract_hog_features(X_train)
X_test_hog = extract_hog_features(X_test)

print("HOG Train:", X_train_hog.shape)
print("HOG Test:", X_test_hog.shape)

# LBP Feature Extraction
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


# Extracting LBP Features
X_train_lbp = extract_lbp_features(X_train)
X_test_lbp = extract_lbp_features(X_test)

print("LBP Train:", X_train_lbp.shape)
print("LBP Test:", X_test_lbp.shape)

# Combining HOG and LBP Features

X_train_combined = np.concatenate(
    [X_train_hog, X_train_lbp],
    axis=1
)

X_test_combined = np.concatenate(
    [X_test_hog, X_test_lbp],
    axis=1
)

print("Combined Train:", X_train_combined.shape)
print("Combined Test:", X_test_combined.shape)


# Applying StandardScaler

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train_combined)
X_test_scaled = scaler.transform(X_test_combined)

print("Scaled Train:", X_train_scaled.shape)
print("Scaled Test:", X_test_scaled.shape)

# Applying PCA

pca = PCA(n_components=0.95, svd_solver='full')

X_train_pca = pca.fit_transform(X_train_scaled)
X_test_pca = pca.transform(X_test_scaled)

print("PCA Train:", X_train_pca.shape)
print("PCA Test:", X_test_pca.shape)

print("Number of Components:", pca.n_components_)
print("Explained Variance:", pca.explained_variance_ratio_.sum())



# Saving Extracted Features

np.savez(
    "data/features_data.npz",
    X_train=X_train_pca,
    X_test=X_test_pca,
    y_train=y_train,
    y_test=y_test
)

# Saving Scaler and PCA

joblib.dump(
    {
        "scaler": scaler,
        "pca": pca
    },
    "data/feature_transformers.joblib"
)

print("Features and Transformers Saved Successfully!")