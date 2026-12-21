import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris, load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import (
    silhouette_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

# ==========================================
# PART 1: UNSUPERVISED LEARNING (Clustering & PCA)
# ==========================================
iris = load_iris(as_frame=True)
X_iris = iris.data
scaler_iris = StandardScaler()
X_iris_scaled = scaler_iris.fit_transform(X_iris)

# 1. Dimensionality Reduction (PCA to 2 components)
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_iris_scaled)
print(f"PCA Explained Variance Ratio: {pca.explained_variance_ratio_.round(4)}")
print(f"Total Variance Retained (2 PCs): {pca.explained_variance_ratio_.sum():.4f}\n")

# 2. K-Means Clustering (k=3)
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
kmeans_labels = kmeans.fit_predict(X_iris_scaled)
km_sil = silhouette_score(X_iris_scaled, kmeans_labels)
print(f"K-Means Silhouette Score (k=3): {km_sil:.4f}")

# 3. Hierarchical (Agglomerative) Clustering (n_clusters=3)
agg = AgglomerativeClustering(n_clusters=3)
agg_labels = agg.fit_predict(X_iris_scaled)
agg_sil = silhouette_score(X_iris_scaled, agg_labels)
print(f"Hierarchical Clustering Silhouette Score (k=3): {agg_sil:.4f}\n")

# Save Clustering PCA Plot
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), dpi=150)
axes[0].scatter(X_pca[:, 0], X_pca[:, 1], c=kmeans_labels, cmap="viridis", s=45, edgecolor="k")
axes[0].set_title(f"K-Means Clustering (Silhouette: {km_sil:.3f})")
axes[0].set_xlabel("PC 1")
axes[0].set_ylabel("PC 2")

axes[1].scatter(X_pca[:, 0], X_pca[:, 1], c=agg_labels, cmap="plasma", s=45, edgecolor="k")
axes[1].set_title(f"Hierarchical Clustering (Silhouette: {agg_sil:.3f})")
axes[1].set_xlabel("PC 1")
axes[1].set_ylabel("PC 2")

plt.tight_layout()
plt.savefig("clustering_pca.png")
plt.close()

# ==========================================
# PART 2: MODEL EVALUATION & HYPERPARAMETER TUNING
# ==========================================
bc = load_breast_cancer(as_frame=True)
X_bc, y_bc = bc.data, bc.target

X_train, X_test, y_train, y_test = train_test_split(
    X_bc, y_bc, test_size=0.2, random_state=42
)

scaler_bc = StandardScaler()
X_train_scaled = scaler_bc.fit_transform(X_train)
X_test_scaled = scaler_bc.transform(X_test)

# 1. 5-Fold Cross-Validation (Logistic Regression baseline)
lr = LogisticRegression(max_iter=1000, random_state=42)
cv_scores = cross_val_score(lr, X_train_scaled, y_train, cv=5, scoring="f1")
print(f"Logistic Regression 5-Fold CV F1 Scores: {cv_scores.round(4)}")
print(f"Mean CV F1 Score: {cv_scores.mean():.4f}\n")

# 2. Hyperparameter Tuning (GridSearchCV on Random Forest)
param_grid = {
    "n_estimators": [50, 100, 150],
    "max_depth": [None, 5, 10],
}
grid = GridSearchCV(
    RandomForestClassifier(random_state=42),
    param_grid=param_grid,
    cv=5,
    scoring="roc_auc",
    n_jobs=-1,
)
grid.fit(X_train_scaled, y_train)
best_rf = grid.best_estimator_
print(f"Best Random Forest Params: {grid.best_params_}")
print(f"Best CV ROC-AUC: {grid.best_score_:.4f}\n")

# 3. Test Set Evaluation: Confusion Matrix, Classification Report, ROC-AUC
y_pred = best_rf.predict(X_test_scaled)
y_proba = best_rf.predict_proba(X_test_scaled)[:, 1]
test_auc = roc_auc_score(y_test, y_proba)

print("Confusion Matrix (Tuned Random Forest):")
cm = confusion_matrix(y_test, y_pred)
print(cm)
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=bc.target_names))
print(f"Test ROC-AUC Score: {test_auc:.4f}")

# Save Confusion Matrix & ROC Curve Plot
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), dpi=150)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=bc.target_names, yticklabels=bc.target_names, ax=axes[0])
axes[0].set_title("Confusion Matrix (Tuned Random Forest)")
axes[0].set_xlabel("Predicted")
axes[0].set_ylabel("Actual")

fpr, tpr, _ = roc_curve(y_test, y_proba)
axes[1].plot(fpr, tpr, label=f"ROC Curve (AUC = {test_auc:.4f})", color="#1F4E78", lw=2)
axes[1].plot([0, 1], [0, 1], "k--", lw=1)
axes[1].set_title("ROC Curve (Tuned Random Forest)")
axes[1].set_xlabel("False Positive Rate")
axes[1].set_ylabel("True Positive Rate")
axes[1].legend(loc="lower right")

plt.tight_layout()
plt.savefig("evaluation_plots.png")
plt.close()

print("\nSaved plots: clustering_pca.png and evaluation_plots.png")
