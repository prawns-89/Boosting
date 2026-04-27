import xgboost as xgb
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, roc_curve, auc, precision_recall_curve
import matplotlib.pyplot as plt
import os

def load_data():
    train_path = 'data/raw/train_split.csv'
    val_path = 'data/raw/val_split.csv'
    test_path = 'data/raw/test_split.csv'
    
    if not all(os.path.exists(p) for p in [train_path, val_path, test_path]):
        print("Error: raw dataset files not found.")
        return None, None, None, None, None, None

    print("Loading raw data...")
    # Using low_memory=False because the file is large and has mixed types
    train_df = pd.read_csv(train_path, low_memory=False)
    val_df = pd.read_csv(val_path, low_memory=False)
    test_df = pd.read_csv(test_path, low_memory=False)
    
    # Drop non-numeric and metadata columns
    cols_to_drop = ['user_id', 'split', 'first_tweet_ts', 'last_tweet_ts', 'top_source']
    
    X_train = train_df.drop(['label'] + cols_to_drop, axis=1)
    y_train = train_df['label']
    
    X_val = val_df.drop(['label'] + cols_to_drop, axis=1)
    y_val = val_df['label']
    
    X_test = test_df.drop(['label'] + cols_to_drop, axis=1)
    y_test = test_df['label']
    
    # Ensure all data is numeric (XGBoost requirement if not using categorical features explicitly)
    # We've dropped the known string columns, but let's be safe.
    X_train = X_train.apply(pd.to_numeric, errors='coerce')
    X_val = X_val.apply(pd.to_numeric, errors='coerce')
    X_test = X_test.apply(pd.to_numeric, errors='coerce')

    return X_train, X_val, X_test, y_train, y_val, y_test

def train_and_evaluate():
    X_train, X_val, X_test, y_train, y_val, y_test = load_data()
    if X_train is None:
        return

    # Initialize XGBoost model
    print(f"Training XGBoost model on raw dataset with {X_train.shape[1]} features...")
    model = xgb.XGBClassifier(
        use_label_encoder=False, 
        eval_metric=['logloss', 'error'], 
        random_state=42,
        n_estimators=100,
        early_stopping_rounds=10,
        tree_method='hist' # Faster for large datasets
    )
    
    # Train model
    eval_set = [(X_train, y_train), (X_val, y_val)]
    model.fit(X_train, y_train, eval_set=eval_set, verbose=10)

    # Predictions
    print("Evaluating model...")
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    # Metrics
    train_accuracy = accuracy_score(y_train, y_train_pred)
    test_accuracy = accuracy_score(y_test, y_test_pred)
    print(f"Training Accuracy: {train_accuracy:.4f}")
    print(f"Test Accuracy: {test_accuracy:.4f}")
    
    if (train_accuracy - test_accuracy) > 0.05:
        print("WARNING: Possible overfitting detected.")
    else:
        print("Model generalization looks healthy.")

    print("\nClassification Report (Test Set):")
    print(classification_report(y_test, y_test_pred))

    # Save model
    os.makedirs('models', exist_ok=True)
    model.save_model('models/xgb_raw_model.json')
    print("Model saved to models/xgb_raw_model.json")

    # Generate Probabilities
    y_prob = model.predict_proba(X_test)[:, 1]

    os.makedirs('results/raw', exist_ok=True)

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
    plt.title('Receiver Operating Characteristic (Raw)')
    plt.legend(loc="lower right")
    plt.savefig('results/raw/roc_curve.png')
    plt.close()
    print("ROC curve saved to results/raw/roc_curve.png")

    # Plot Precision-Recall Curve
    precision, recall, _ = precision_recall_curve(y_test, y_prob)
    
    plt.figure()
    plt.plot(recall, precision, color='blue', lw=2, label='Precision-Recall curve')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve (Raw)')
    plt.legend(loc="lower left")
    plt.savefig('results/raw/precision_recall_curve.png')
    plt.close()
    print("Precision-Recall curve saved to results/raw/precision_recall_curve.png")

    # Plot Learning Curves
    results = model.evals_result()
    epochs = len(results['validation_0']['logloss'])
    x_axis = range(0, epochs)
    
    # Plot Log Loss
    plt.figure()
    plt.plot(x_axis, results['validation_0']['logloss'], label='Train')
    plt.plot(x_axis, results['validation_1']['logloss'], label='Val')
    plt.legend()
    plt.ylabel('Log Loss')
    plt.xlabel('Epochs')
    plt.title('XGBoost Log Loss')
    plt.savefig('results/raw/learning_curve_loss.png')
    plt.close()

    # Plot Classification Error
    plt.figure()
    plt.plot(x_axis, results['validation_0']['error'], label='Train')
    plt.plot(x_axis, results['validation_1']['error'], label='Val')
    plt.legend()
    plt.ylabel('Classification Error')
    plt.xlabel('Epochs')
    plt.title('XGBoost Classification Error')
    plt.savefig('results/raw/learning_curve_error.png')
    plt.close()
    
    print("Learning curves saved to results/raw/learning_curve_loss.png and learning_curve_error.png")

    # Plot Confusion Matrix
    from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
    cm = confusion_matrix(y_test, y_test_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=model.classes_)
    
    plt.figure(figsize=(8, 6))
    disp.plot(cmap=plt.cm.Blues)
    plt.title('Confusion Matrix (Raw)')
    plt.savefig('results/raw/confusion_matrix.png')
    plt.close()
    print("Confusion matrix saved to results/raw/confusion_matrix.png")

    # Plot Feature Importance
    plt.figure(figsize=(10, 15))
    xgb.plot_importance(model, max_num_features=30, height=0.8, title='Top 30 Feature Importances')
    plt.tight_layout()
    plt.savefig('results/raw/feature_importance.png')
    plt.close()
    print("Feature importance plot saved to results/raw/feature_importance.png")

    # Save feature importances to CSV
    importance_type = 'weight'
    importances = model.get_booster().get_score(importance_type=importance_type)
    importance_df = pd.DataFrame({
        'feature': list(importances.keys()),
        'importance': list(importances.values())
    }).sort_values(by='importance', ascending=False)
    importance_df.to_csv('results/raw/feature_importances.csv', index=False)
    print("Feature importances saved to results/raw/feature_importances.csv")

if __name__ == '__main__':
    train_and_evaluate()
