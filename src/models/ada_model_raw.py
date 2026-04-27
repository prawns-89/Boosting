import pandas as pd
import numpy as np
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, roc_curve, auc, precision_recall_curve, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import os
import joblib

def load_data():
    train_path = 'data/raw/train_split.csv'
    val_path = 'data/raw/val_split.csv'
    test_path = 'data/raw/test_split.csv'
    
    if not all(os.path.exists(p) for p in [train_path, val_path, test_path]):
        print("Error: raw dataset files not found.")
        return None, None, None, None, None, None

    print("Loading raw data...")
    train_df = pd.read_csv(train_path, low_memory=False)
    val_df = pd.read_csv(val_path, low_memory=False)
    test_df = pd.read_csv(test_path, low_memory=False)
    
    cols_to_drop = ['user_id', 'split', 'first_tweet_ts', 'last_tweet_ts', 'top_source']
    
    X_train = train_df.drop(['label'] + cols_to_drop, axis=1)
    y_train = train_df['label']
    
    X_val = val_df.drop(['label'] + cols_to_drop, axis=1)
    y_val = val_df['label']
    
    X_test = test_df.drop(['label'] + cols_to_drop, axis=1)
    y_test = test_df['label']
    
    X_train = X_train.apply(pd.to_numeric, errors='coerce').fillna(0)
    X_val = X_val.apply(pd.to_numeric, errors='coerce').fillna(0)
    X_test = X_test.apply(pd.to_numeric, errors='coerce').fillna(0)

    return X_train, X_val, X_test, y_train, y_val, y_test

def train_and_evaluate():
    X_train, X_val, X_test, y_train, y_val, y_test = load_data()
    if X_train is None:
        return

    # Oversample the minority class (bots = 1)
    print("Oversampling the minority class (bots)...")
    X_train_majority = X_train[y_train == 0]
    X_train_minority = X_train[y_train == 1]
    y_train_majority = y_train[y_train == 0]
    y_train_minority = y_train[y_train == 1]

    # Upsample minority to match majority
    n_majority = len(y_train_majority)
    X_train_minority_upsampled = X_train_minority.sample(n=n_majority, replace=True, random_state=42)
    y_train_minority_upsampled = y_train_minority.sample(n=n_majority, replace=True, random_state=42)

    X_train = pd.concat([X_train_majority, X_train_minority_upsampled])
    y_train = pd.concat([y_train_majority, y_train_minority_upsampled])
    
    print(f"New training set shape: {X_train.shape}, Class balance:\n{y_train.value_counts()}")

    # Initialize AdaBoost model with a 2-layer (depth=2) decision tree
    print("Training AdaBoost model (base depth=2)...")
    base_estimator = DecisionTreeClassifier(max_depth=2)
    model = AdaBoostClassifier(
        estimator=base_estimator,
        n_estimators=50,
        random_state=42
    )
    
    # Train model
    model.fit(X_train, y_train)

    # Predictions
    print("Evaluating model...")
    y_test_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    
    # Metrics
    test_accuracy = accuracy_score(y_test, y_test_pred)
    print(f"Test Accuracy: {test_accuracy:.4f}")
    
    print("\nClassification Report (Test Set):")
    print(classification_report(y_test, y_test_pred))

    # Save model
    os.makedirs('models', exist_ok=True)
    joblib.dump(model, 'models/ada_raw_model.joblib')
    print("Model saved to models/ada_raw_model.joblib")

    os.makedirs('results/ada_raw', exist_ok=True)

    # Plot ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)
    
    plt.figure()
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve (AdaBoost Raw)')
    plt.legend(loc="lower right")
    plt.savefig('results/ada_raw/roc_curve.png')
    plt.close()

    # Plot Confusion Matrix
    cm = confusion_matrix(y_test, y_test_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=model.classes_)
    plt.figure(figsize=(8, 6))
    disp.plot(cmap=plt.cm.Blues)
    plt.title('Confusion Matrix (AdaBoost Raw)')
    plt.savefig('results/ada_raw/confusion_matrix.png')
    plt.close()

    # Plot Feature Importance
    # AdaBoost with Decision Trees has feature_importances_
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1][:30]
    plt.figure(figsize=(10, 12))
    plt.title("Top 30 Feature Importances (AdaBoost)")
    plt.barh(range(len(indices)), importances[indices], align="center")
    plt.yticks(range(len(indices)), [X_train.columns[i] for i in indices])
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig('results/ada_raw/feature_importance.png')
    plt.close()

    # Save feature importances to CSV
    importance_df = pd.DataFrame({
        'feature': X_train.columns,
        'importance': importances
    }).sort_values(by='importance', ascending=False)
    importance_df.to_csv('results/ada_raw/feature_importances.csv', index=False)
    
    print("Results and plots saved to results/ada_raw/")

if __name__ == '__main__':
    train_and_evaluate()
