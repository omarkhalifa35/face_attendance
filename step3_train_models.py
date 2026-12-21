"""Member 3 - train 5 models with GridSearchCV and save them."""
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from config import *

X_train = np.load(ARTIFACTS / "X_train_final.npy")
y_train = np.load(ARTIFACTS / "y_train_final.npy")
print("Train:", X_train.shape, "| classes:", len(np.unique(y_train)))

models = {
    "KNN": (KNeighborsClassifier(), {"n_neighbors": [3, 5, 7], "weights": ["uniform", "distance"],
                                     "metric": ["euclidean", "manhattan"]}),
    "SVM": (SVC(), {"C": [1, 10, 100], "kernel": ["rbf", "linear"], "gamma": ["scale", "auto"]}),
    "Decision Tree": (DecisionTreeClassifier(random_state=SEED),
                      {"criterion": ["gini", "entropy"], "max_depth": [None, 10, 20, 30],
                       "min_samples_split": [2, 5], "min_samples_leaf": [1, 2]}),
    "Random Forest": (RandomForestClassifier(random_state=SEED, n_jobs=-1),
                      {"n_estimators": [100, 200], "max_depth": [None, 20, 30],
                       "min_samples_split": [2, 5], "max_features": ["sqrt", "log2"]}),
    "Logistic Regression": (LogisticRegression(max_iter=3000, random_state=SEED),
                            {"C": [0.1, 1, 10], "solver": ["lbfgs"], "class_weight": [None, "balanced"]}),
}

cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
results = []
for name, (model, params) in models.items():
    print("\nTraining:", name)
    gs = GridSearchCV(model, params, scoring="f1_macro", cv=cv, n_jobs=-1, verbose=1, refit=True)
    gs.fit(X_train, y_train)
    joblib.dump(gs.best_estimator_, ARTIFACTS / (name.lower().replace(" ", "_") + ".pkl"))
    results.append({"Model": name, "Best CV F1-Macro": gs.best_score_, "Best Parameters": gs.best_params_})
    print("Best:", gs.best_params_, "| CV F1-macro:", round(gs.best_score_, 4))

pd.DataFrame(results).sort_values("Best CV F1-Macro", ascending=False).to_csv(
    REPORTS / "training_results.csv", index=False)
print("Step 3 done.")
