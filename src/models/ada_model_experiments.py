import pandas as pd
import numpy as np
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (accuracy_score, classification_report, roc_curve,
                             auc, confusion_matrix, ConfusionMatrixDisplay, f1_score, precision_recall_curve)
import matplotlib.pyplot as plt
import os
import joblib

# Features to explicitly drop regardless of importance ranking
FEATURES_TO_EXCLUDE = [
    'is_verified',                    # shortcut, not generalizable
    'ff_ratio',                       # zero importance
    'frac_has_media',                 # zero importance
    'frac_has_urls',                  # zero importance
    'n_unique_mention_targets_approx',# zero importance
    'max_hashtag_share'               # zero importance
]

def load_and_filter_data():
    train_path = 'data/raw/train_split.csv'
    val_path   = 'data/raw/val_split.csv'
    test_path  = 'data/raw/test_split.csv'
    fi_path    = 'results/raw/feature_importances.csv'

    if not all(os.path.exists(p) for p in [train_path, val_path, test_path, fi_path]):
        print("Error: Missing dataset or feature importance files.")
        return [None] * 7

    print("Loading raw data...")
    train_df = pd.read_csv(train_path, low_memory=False)
    val_df   = pd.read_csv(val_path,   low_memory=False)
    test_df  = pd.read_csv(test_path,  low_memory=False)

    # Load top 20 features but exclude known bad ones
    fi_df = pd.read_csv(fi_path)
    top_features = [
        f for f in fi_df['feature'].head(20).tolist()
        if f not in FEATURES_TO_EXCLUDE
    ]
    print(f"Features after exclusions ({len(top_features)}): {top_features}")

    def prepare(df):
        return df[top_features].apply(pd.to_numeric, errors='coerce').fillna(0)

    X_train = prepare(train_df); y_train = train_df['label']
    X_val   = prepare(val_df);   y_val   = val_df['label']
    X_test  = prepare(test_df);  y_test  = test_df['label']

    return X_train, X_val, X_test, y_train, y_val, y_test, top_features


def find_best_threshold(model, X_val, y_val):
    """Use validation set to find threshold that maximises F1."""
    y_prob = model.predict_proba(X_val)[:, 1]
    
    best_thresh, best_f1 = 0.5, 0.0
    print("\nThreshold tuning on validation set:")
    for thresh in np.arange(0.3, 0.75, 0.05):
        y_pred = (y_prob >= thresh).astype(int)
        f1 = f1_score(y_val, y_pred)
        p  = (y_pred[y_val == 1]).mean()  # rough precision proxy
        print(f"  Threshold {thresh:.2f} → F1: {f1:.4f}")
        if f1 > best_f1:
            best_f1    = f1
            best_thresh = thresh

    print(f"\nBest threshold: {best_thresh:.2f} (F1={best_f1:.4f})")
    return best_thresh


def evaluate_and_save(model, X_val, y_val, X_test, y_test,
                      top_features, out_dir, model_name, threshold=None):
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs('models', exist_ok=True)

    # Auto-tune threshold if not provided
    if threshold is None:
        threshold = find_best_threshold(model, X_val, y_val)

    print(f"\nEvaluating on test set with threshold={threshold:.2f}...")
    y_prob      = model.predict_proba(X_test)[:, 1]
    y_test_pred = (y_prob >= threshold).astype(int)

    print(f"Test Accuracy: {accuracy_score(y_test, y_test_pred):.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_test_pred))

    # Save model
    joblib.dump(model, f'models/{model_name}')
    print(f"Model saved to models/{model_name}")

    label = out_dir.split('/')[-1]

    # ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)
    plt.figure()
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'AUC = {roc_auc:.2f}')
    plt.plot([0, 1], [0, 1], 'navy', lw=2, linestyle='--')
    plt.xlabel('False Positive Rate'); plt.ylabel('True Positive Rate')
    plt.title(f'ROC Curve ({label})')
    plt.legend(loc='lower right')
    plt.savefig(os.path.join(out_dir, 'roc_curve.png')); plt.close()

    # Precision-Recall Curve
    precision, recall, _ = precision_recall_curve(y_test, y_prob)
    plt.figure()
    plt.plot(recall, precision, color='blue', lw=2, label='PR Curve')
    plt.xlabel('Recall'); plt.ylabel('Precision')
    plt.title(f'Precision-Recall Curve ({label})')
    plt.legend(loc='lower left')
    plt.savefig(os.path.join(out_dir, 'precision_recall_curve.png')); plt.close()

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_test_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[0, 1])
    plt.figure(figsize=(8, 6))
    disp.plot(cmap=plt.cm.Blues)
    plt.title(f'Confusion Matrix ({label}, th={threshold:.2f})')
    plt.savefig(os.path.join(out_dir, 'confusion_matrix.png')); plt.close()

    # Feature Importances
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    plt.figure(figsize=(10, 8))
    plt.title(f'Feature Importances ({label})')
    plt.barh(range(len(indices)), importances[indices])
    plt.yticks(range(len(indices)), [top_features[i] for i in indices])
    plt.gca().invert_yaxis(); plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'feature_importance.png')); plt.close()

    pd.DataFrame({'feature': top_features, 'importance': importances}) \
      .sort_values('importance', ascending=False) \
      .to_csv(os.path.join(out_dir, 'feature_importances.csv'), index=False)

    print(f"Results saved to {out_dir}")


def run_pipeline(X_train, X_val, X_test, y_train, y_val, y_test,
                 top_features, oversample_ratio=None,
                 out_dir='results/ada', model_name='ada_model.joblib'):

    label = f"ratio=1:{int(1/oversample_ratio)}" if oversample_ratio else "no oversampling"
    print(f"\n{'='*50}\nPIPELINE: {label}\n{'='*50}")

    if oversample_ratio:
        majority = X_train[y_train == 0]
        minority = X_train[y_train == 1]
        y_maj    = y_train[y_train == 0]
        y_min    = y_train[y_train == 1]

        n_target = int(len(majority) * oversample_ratio)
        print(f"Upsampling minority: {len(y_min)} → {n_target}")

        X_min_up = minority.sample(n=n_target, replace=True, random_state=42)
        y_min_up = y_min.sample(n=n_target,    replace=True, random_state=42)

        X_train_fit = pd.concat([majority, X_min_up])
        y_train_fit = pd.concat([y_maj,    y_min_up])
    else:
        X_train_fit = X_train
        y_train_fit = y_train

    print(f"Training set size: {X_train_fit.shape}, balance:\n{y_train_fit.value_counts()}")

    model = AdaBoostClassifier(
        estimator=DecisionTreeClassifier(max_depth=2),
        n_estimators=200,       # increased from 50
        random_state=42
    )
    print("Training...")
    model.fit(X_train_fit, y_train_fit)

    # Threshold tuned on validation set, evaluated on test set
    evaluate_and_save(model, X_val, y_val, X_test, y_test,
                      top_features, out_dir, model_name)


if __name__ == '__main__':
    X_train, X_val, X_test, y_train, y_val, y_test, top_features = load_and_filter_data()
    if X_train is None:
        exit()

    # No oversampling + threshold tuning
    run_pipeline(X_train, X_val, X_test, y_train, y_val, y_test,
                 top_features,
                 oversample_ratio=None,
                 out_dir='results/ada_fs_no_os',
                 model_name='ada_fs_no_os.joblib')

    # Partial oversampling 1:2 + threshold tuning
    run_pipeline(X_train, X_val, X_test, y_train, y_val, y_test,
                 top_features,
                 oversample_ratio=0.5,
                 out_dir='results/ada_fs_os_ratio0.5',
                 model_name='ada_fs_os_ratio0.5.joblib')