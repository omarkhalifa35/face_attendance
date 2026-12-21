"""Member 2 - HOG + LBP, StandardScaler, PCA."""
import joblib
import matplotlib.pyplot as plt
import numpy as np
from skimage.feature import hog, local_binary_pattern
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from config import *

X_train = np.load(ARTIFACTS / "X_train_images.npy")
X_test = np.load(ARTIFACTS / "X_test_images.npy")
y_train = np.load(ARTIFACTS / "y_train.npy")
y_test = np.load(ARTIFACTS / "y_test.npy")


def extract_features(images):
    hogs, lbps = [], []
    for img in images:
        img = (img * 255).astype(np.uint8)
        hogs.append(hog(img, orientations=9, pixels_per_cell=(8, 8),
                        cells_per_block=(2, 2), block_norm="L2-Hys"))
        lbp = local_binary_pattern(img, P=8, R=1, method="uniform")
        hist, _ = np.histogram(lbp.ravel(), bins=np.arange(0, 11), range=(0, 10), density=True)
        lbps.append(hist)
    return np.array(hogs), np.array(lbps)


tr_hog, tr_lbp = extract_features(X_train)
te_hog, te_lbp = extract_features(X_test)
print("HOG:", tr_hog.shape, "LBP:", tr_lbp.shape)

X_train_comb = np.concatenate([tr_hog, tr_lbp], axis=1)
X_test_comb = np.concatenate([te_hog, te_lbp], axis=1)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_comb)
X_test_scaled = scaler.transform(X_test_comb)

pca = PCA(n_components=0.95, svd_solver="full")
X_train_pca = pca.fit_transform(X_train_scaled)
X_test_pca = pca.transform(X_test_scaled)
before, after = X_train_scaled.shape[1], X_train_pca.shape[1]
print(f"Before PCA: {before} | After PCA: {after} | reduction: {(1 - after / before) * 100:.2f}%")

plt.figure(figsize=(7, 5))
plt.bar(["Before PCA", "After PCA"], [before, after], color=["steelblue", "orange"])
plt.ylabel("Number of Features"); plt.title("Feature Dimensions Before and After PCA")
plt.savefig(REPORTS / "pca_dimensions.png", dpi=150); plt.close()

joblib.dump(scaler, ARTIFACTS / "feature_scaler.pkl")
joblib.dump(pca, ARTIFACTS / "pca_model.pkl")
np.save(ARTIFACTS / "X_train_final.npy", X_train_pca)
np.save(ARTIFACTS / "X_test_final.npy", X_test_pca)
np.save(ARTIFACTS / "y_train_final.npy", y_train)
np.save(ARTIFACTS / "y_test_final.npy", y_test)
print("Step 2 done.")
