"""
model.py – trains & evaluates multiple ML models on the
merged STATS19 parquet produced by preprocess.py.

Splitting logic:
    - Train  = all years except the last two
    - Valid  = penultimate year
    - Test   = most recent year
Falls back to a stratified 80/20 split if only one year exists.
"""

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import time

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (classification_report, roc_auc_score, 
                           ConfusionMatrixDisplay, roc_curve, auc, 
                           precision_recall_curve, average_precision_score)

DATA_PATH = Path("data/accidents_2019_2023.parquet")   
MODEL_FILE = Path("best_model_accident_severity.joblib")
TREE_PNG = Path("decision_tree_depth3.png")
CM_PNG = Path("confusion_matrix.png")
RESULTS_DIR = Path("model_results")


# -------------------------------------------------------------------
# 1. Load & dynamic split -------------------------------------------
# -------------------------------------------------------------------
def load_data():
    df = pd.read_parquet(DATA_PATH)

    years = np.sort(df.accident_year.unique())
    if len(years) >= 3:
        train_years = years[:-2]         # all but last two
        valid_year = years[-2]
        test_year = years[-1]

        train = df[df.accident_year.isin(train_years)]
        valid = df[df.accident_year == valid_year]
        test = df[df.accident_year == test_year]
    else:
        # not enough distinct years – do stratified 80/20 on whole set
        train, test = train_test_split(
            df,
            test_size=0.2,
            stratify=df["serious"],
            random_state=42
        )
        valid = test.copy()

    y_train, y_valid, y_test = train.serious, valid.serious, test.serious
    X_train = train.drop(columns=["serious", "accident_index"])
    X_valid = valid.drop(columns=["serious", "accident_index"])
    X_test = test.drop(columns=["serious", "accident_index"])

    print(f"Years detected: {years}")
    print(f"Train set: {X_train.shape[0]} samples, {X_train.shape[1]} features")
    print(f"Valid set: {X_valid.shape[0]} samples, {X_valid.shape[1]} features")
    print(f"Test set: {X_test.shape[0]} samples, {X_test.shape[1]} features")
    
    # Check class distribution
    print(f"Train class distribution: {np.bincount(y_train)}, {y_train.mean()*100:.1f}% serious")
    print(f"Valid class distribution: {np.bincount(y_valid)}, {y_valid.mean()*100:.1f}% serious")
    print(f"Test class distribution: {np.bincount(y_test)}, {y_test.mean()*100:.1f}% serious")
    
    return X_train, X_valid, X_test, y_train, y_valid, y_test


# -------------------------------------------------------------------
# 2. Build multiple model pipelines ---------------------------------
# -------------------------------------------------------------------
def build_multiple_models(X: pd.DataFrame):
    """Build multiple model pipelines for comparison."""
    num_cols = X.select_dtypes("number").columns.tolist()
    cat_cols = X.select_dtypes("object").columns.tolist()

    num_pipe = Pipeline([("imp", SimpleImputer(strategy="median"))])
    cat_pipe = Pipeline([
        ("imp", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore"))
    ])

    pre = ColumnTransformer(
        [("num", num_pipe, num_cols),
         ("cat", cat_pipe, cat_cols)]
    )
    
    # Create multiple models
    models = {
        "Decision Tree": DecisionTreeClassifier(
            criterion="gini",
            max_depth=12,
            min_samples_leaf=200,
            class_weight={0: 1, 1: 4},
            random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=15,
            min_samples_leaf=50,
            class_weight={0: 1, 1: 4},
            random_state=42,
            n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=100,
            max_depth=5,
            random_state=42
        ),
        "Logistic Regression": LogisticRegression(
            class_weight={0: 1, 1: 4},
            random_state=42,
            max_iter=500
        )
    }
    
    return {name: Pipeline([("pre", pre), ("clf", model)]) 
            for name, model in models.items()}


# -------------------------------------------------------------------
# 3. Evaluate and visualize models ----------------------------------
# -------------------------------------------------------------------
def evaluate_model(name, model, X_valid, y_valid, X_test, y_test):
    """Evaluate a single model and print metrics."""
    print(f"\n--- {name} ---")
    
    print("Validation set:")
    val_preds = model.predict(X_valid)
    val_probs = model.predict_proba(X_valid)[:, 1]
    print(classification_report(y_valid, val_preds, digits=3))
    print("ROC-AUC:", roc_auc_score(y_valid, val_probs))
    
    print("Test set:")
    test_preds = model.predict(X_test)
    test_probs = model.predict_proba(X_test)[:, 1]
    print(classification_report(y_test, test_preds, digits=3))
    print("ROC-AUC:", roc_auc_score(y_test, test_probs))
    
    return test_preds, test_probs


def cross_validate_best_model(X_train, y_train, best_model, best_name):
    """Run cross-validation on the best model."""
    print(f"\n--- Cross-validating {best_name} model...")
    # Use stratified 5-fold CV
    cv_scores = cross_val_score(best_model, X_train, y_train, 
                               cv=5, scoring='roc_auc', n_jobs=-1)
    
    print(f"Cross-validation ROC-AUC scores: {cv_scores}")
    print(f"Mean CV ROC-AUC: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")
    
    return cv_scores


def tune_hyperparameters(X_train, y_train, X_valid, y_valid, best_name, best_model):
    """Tune hyperparameters for the best model."""
    print(f"\n--- Tuning hyperparameters for {best_name}...")
    
    # Different parameter grids based on model type
    if best_name == "Decision Tree":
        param_grid = {
            'clf__max_depth': [10, 12, 15],
            'clf__min_samples_leaf': [100, 200, 300],
            'clf__class_weight': [{0: 1, 1: 3}, {0: 1, 1: 4}, {0: 1, 1: 5}]
        }
    elif best_name == "Random Forest":
        param_grid = {
            'clf__n_estimators': [50, 100, 150],
            'clf__max_depth': [10, 15, 20],
            'clf__min_samples_leaf': [25, 50, 75]
        }
    elif best_name == "Gradient Boosting":
        param_grid = {
            'clf__n_estimators': [50, 100, 150],
            'clf__max_depth': [3, 5, 7],
            'clf__learning_rate': [0.05, 0.1, 0.2]
        }
    elif best_name == "Logistic Regression":
        param_grid = {
            'clf__C': [0.1, 1.0, 10.0],
            'clf__class_weight': [{0: 1, 1: 3}, {0: 1, 1: 4}, {0: 1, 1: 5}]
        }
    else:
        print(f"Tuning not configured for {best_name}, skipping.")
        return best_model
    
    # use a subset of training data for faster grid search
    X_subset = X_train
    y_subset = y_train
    if X_train.shape[0] > 10000:
        subset_idx = np.random.choice(X_train.shape[0], 10000, replace=False)
        X_subset = X_train.iloc[subset_idx]
        y_subset = y_train.iloc[subset_idx]
    
    # Grid search with validation set for scoring
    grid_search = GridSearchCV(
        best_model, param_grid, cv=3, scoring='roc_auc', n_jobs=-1
    )
    
    start_time = time.time()
    grid_search.fit(X_subset, y_subset)
    elapsed = time.time() - start_time
    
    print(f"Grid search completed in {elapsed:.2f} seconds")
    print(f"Best parameters: {grid_search.best_params_}")
    print(f"Best cross-validation score: {grid_search.best_score_:.3f}")
    
    # Evaluate the tuned model on validation set
    tuned_model = grid_search.best_estimator_
    val_probs = tuned_model.predict_proba(X_valid)[:, 1]
    tuned_roc_auc = roc_auc_score(y_valid, val_probs)
    
    print(f"Tuned model validation ROC-AUC: {tuned_roc_auc:.3f}")
    
    return tuned_model if tuned_roc_auc > roc_auc_score(y_valid, best_model.predict_proba(X_valid)[:, 1]) else best_model


def analyze_feature_importance(model, X, output_file='feature_importance.png'):
    """Plot feature importance for tree-based models."""
    if hasattr(model.named_steps["clf"], "feature_importances_"):
        importances = model.named_steps["clf"].feature_importances_
        feature_names = model.named_steps["pre"].get_feature_names_out()
        
        indices = np.argsort(importances)[::-1]
        top_n = min(20, len(indices))  # Show top 20 features or all if less
        
        plt.figure(figsize=(10, 8))
        plt.title("Feature Importances")
        plt.barh(range(top_n), importances[indices[:top_n]], color='b', align='center')
        plt.yticks(range(top_n), [feature_names[i] for i in indices[:top_n]])
        plt.xlabel('Relative Importance')
        plt.tight_layout()
        plt.savefig(RESULTS_DIR / output_file, dpi=200, bbox_inches="tight")
        plt.show()  
        plt.close()
        print(f"✔ Feature importance plot saved to {RESULTS_DIR / output_file}")
        #  return the top features and their importance scores
        top_features = [(feature_names[i], importances[i]) for i in indices[:top_n]]
        print("\nTop features by importance:")
        for feature, importance in top_features:
            print(f"  {feature}: {importance:.4f}")
        
        return top_features
    else:
        print("This model doesn't support feature importances")
        return None


def plot_roc_curves(results, y_test, output_file='roc_curves_comparison.png'):
    """Plot ROC curves for all models."""
    plt.figure(figsize=(10, 8))
    
    for name, res in results.items():
        fpr, tpr, _ = roc_curve(y_test, res['test_probs'])
        roc_auc = auc(fpr, tpr)  # Calculate AUC from curves
        plt.plot(fpr, tpr, label=f"{name} (AUC = {roc_auc:.3f})")
    
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('ROC Curves Comparison', fontsize=14)
    plt.legend(loc="lower right", fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.savefig(RESULTS_DIR / output_file, dpi=200, bbox_inches="tight")
    plt.show()  
    plt.close()
    print(f"✔ ROC curves comparison saved to {RESULTS_DIR / output_file}")


def plot_precision_recall_curves(results, y_test, output_file='precision_recall_curves.png'):
    """Plot Precision-Recall curves for all models."""
    plt.figure(figsize=(10, 8))
    
    # Calculate the no-skill line (baseline)
    no_skill = len(y_test[y_test==1]) / len(y_test)
    plt.plot([0, 1], [no_skill, no_skill], 'k--', label='No Skill')
    
    for name, res in results.items():
        precision, recall, _ = precision_recall_curve(y_test, res['test_probs'])
        avg_precision = average_precision_score(y_test, res['test_probs'])
        plt.plot(recall, precision, label=f"{name} (AP = {avg_precision:.3f})")
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Recall', fontsize=12)
    plt.ylabel('Precision', fontsize=12)
    plt.title('Precision-Recall Curves', fontsize=14)
    plt.legend(loc="best", fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.savefig(RESULTS_DIR / output_file, dpi=200, bbox_inches="tight")
    plt.show() 
    plt.close()
    print(f"✔ Precision-Recall curves saved to {RESULTS_DIR / output_file}")


# -------------------------------------------------------------------
# 4. Main function -------------------------------------------------
# -------------------------------------------------------------------
def main():
    # Create results directory
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    
    # Load and split data
    X_train, X_valid, X_test, y_train, y_valid, y_test = load_data()
    
    # Build multiple models
    models = build_multiple_models(X_train)
    
    results = {}
    best_roc_auc = 0
    best_model = None
    best_name = None
    
    # Train and evaluate all models
    for name, pipe in models.items():
        print(f"\n--- Training {name} model...")
        start_time = time.time()
        pipe.fit(X_train, y_train)
        training_time = time.time() - start_time
        print(f"Training completed in {training_time:.2f} seconds")
        
        test_preds, test_probs = evaluate_model(name, pipe, X_valid, y_valid, X_test, y_test)
        test_roc_auc = roc_auc_score(y_test, test_probs)
        
        results[name] = {
            'model': pipe,
            'test_preds': test_preds,
            'test_probs': test_probs,
            'roc_auc': test_roc_auc,
            'training_time': training_time
        }
        
        # Save model confusion matrix
        plt.figure(figsize=(8, 6))
        ConfusionMatrixDisplay.from_predictions(
            y_test, test_preds, 
            display_labels=["Slight (0)", "Serious+ (1)"],
            cmap="Blues", values_format="d")
        plt.title(f"Confusion Matrix - {name}")
        plt.savefig(RESULTS_DIR / f"{name.lower().replace(' ', '_')}_confusion_matrix.png", 
                   dpi=200, bbox_inches="tight")
        plt.show()  
        plt.close()
        
        # Track best model
        if test_roc_auc > best_roc_auc:
            best_roc_auc = test_roc_auc
            best_model = pipe
            best_name = name
    
    print(f"\n--- Best model: {best_name} (ROC-AUC: {best_roc_auc:.3f})")
    
    # Cross-validate the best model
    cv_scores = cross_validate_best_model(X_train, y_train, best_model, best_name)
    
    # Tune hyperparameters for the best model
    tuned_model = tune_hyperparameters(X_train, y_train, X_valid, y_valid, best_name, best_model)
    
    if tuned_model is not best_model:
        print("\n--- Re-evaluating tuned model on test set")
        tuned_preds, tuned_probs = evaluate_model(f"Tuned {best_name}", tuned_model, 
                                                 X_valid, y_valid, X_test, y_test)
        tuned_roc_auc = roc_auc_score(y_test, tuned_probs)
        
        if tuned_roc_auc > best_roc_auc:
            print(f"Tuned model is better! Updating best model.")
            best_model = tuned_model
            best_name = f"Tuned {best_name}"
            best_roc_auc = tuned_roc_auc
            
            # Update results dictionary
            results[best_name] = {
                'model': best_model,
                'test_preds': tuned_preds,
                'test_probs': tuned_probs,
                'roc_auc': tuned_roc_auc
            }
    
    # Save best model
    joblib.dump(best_model, MODEL_FILE)
    print(f"✔ Best model saved to {MODEL_FILE}")
    
    # For Decision Tree, create visualization
    if best_name == "Decision Tree" or best_name == "Tuned Decision Tree":
        clf = best_model.named_steps["clf"]
        plt.figure(figsize=(20, 12))
        plot_tree(
            clf,
            max_depth=3,
            feature_names=best_model.named_steps["pre"].get_feature_names_out(),
            class_names=["Slight", "Serious+"],
            filled=True,
            rounded=True
        )
        plt.title(f"{best_name} – top 3 levels")
        plt.savefig(RESULTS_DIR / TREE_PNG, dpi=300, bbox_inches="tight")
        plt.show()  
        plt.close()
        print(f"✔ Tree visualization saved to {RESULTS_DIR / TREE_PNG}")
    
    # Analyze feature importance
    if best_name in ["Decision Tree", "Random Forest", "Gradient Boosting", 
                    "Tuned Decision Tree", "Tuned Random Forest", "Tuned Gradient Boosting"]:
        analyze_feature_importance(best_model, X_train, 'best_model_feature_importance.png')
    
    # Plot comparison visualizations
    plot_roc_curves(results, y_test)
    plot_precision_recall_curves(results, y_test)
    
    # Print final model comparison table
    print("\n--- Final Model Comparison ---")
    comparison_table = {
        "Model": [],
        "ROC-AUC": [],
        "Training Time (s)": [],
        "Precision (Serious)": [],
        "Recall (Serious)": []
    }
    
    for name, res in results.items():
        from sklearn.metrics import precision_recall_fscore_support
        precision, recall, _, _ = precision_recall_fscore_support(
            y_test, res['test_preds'], average=None
        )
        
        comparison_table["Model"].append(name)
        comparison_table["ROC-AUC"].append(f"{res['roc_auc']:.3f}")
        comparison_table["Training Time (s)"].append(f"{res.get('training_time', 0):.2f}")
        comparison_table["Precision (Serious)"].append(f"{precision[1]:.3f}")
        comparison_table["Recall (Serious)"].append(f"{recall[1]:.3f}")
    
    # Convert to DataFrame for better display
    comparison_df = pd.DataFrame(comparison_table)
    print(comparison_df.to_string(index=False))
    
    # Save comparison table to CSV
    comparison_df.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)
    print(f"✔ Model comparison saved to {RESULTS_DIR / 'model_comparison.csv'}")
    
    print("\nModel training and evaluation completed successfully!")


if __name__ == "__main__":
    main()