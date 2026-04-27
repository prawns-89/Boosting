import xgboost as xgb
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, roc_curve, auc, precision_recall_curve
import matplotlib.pyplot as plt
import os

def load_data():
    train_path = 'data/raw1/d2_train.csv'
    val_path = 'data/raw1/d2_val.csv'
    test_path = 'data/raw1/d2_test.csv'
    
    if not all(os.path.exists(p) for p in [train_path, val_path, test_path]):
        print("Error: raw1 dataset files not found.")
        return None, None, None, None, None, None

    print("Loading raw1 data...")
    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    test_df = pd.read_csv(test_path)
    
    # Drop 'id' and 'label' to get features
    X_train = train_df.drop(['id', 'label'], axis=1)
    y_train = train_df['label']
    
    X_val = val_df.drop(['id', 'label'], axis=1)
    y_val = val_df['label']
    
    X_test = test_df.drop(['id', 'label'], axis=1)
    y_test = test_df['label']
    
    return X_train, X_val, X_test, y_train, y_val, y_test

def train_and_evaluate():
    X_train, X_val, X_test, y_train, y_val, y_test = load_data()
    if X_train is None:
        return

    # Initialize XGBoost model
    print("Training XGBoost model on raw1 dataset...")
    model = xgb.XGBClassifier(
        use_label_encoder=False, 
        eval_metric=['logloss', 'error'], 
        random_state=42,
        n_estimators=100,
        early_stopping_rounds=10
    )
    
    # Train model
    eval_set = [(X_train, y_train), (X_val, y_val)]
    model.fit(X_train, y_train, eval_set=eval_set, verbose=False)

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
        print("WARNING: Possible overfitting detected (large gap between training and test accuracy).")
    else:
        print("Model generalization looks healthy.")

    print("\nClassification Report (Test Set):")
    print(classification_report(y_test, y_test_pred))

    # Save model
    os.makedirs('models', exist_ok=True)
    model.save_model('models/xgb_raw1_model.json')
    print("Model saved to models/xgb_raw1_model.json")

    # Generate Probabilities
    y_prob = model.predict_proba(X_test)[:, 1]

    os.makedirs('results/raw1', exist_ok=True)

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
    plt.title('Receiver Operating Characteristic (Raw1)')
    plt.legend(loc="lower right")
    plt.savefig('results/raw1/roc_curve.png')
    plt.close()
    print("ROC curve saved to results/raw1/roc_curve.png")

    # Plot Precision-Recall Curve
    precision, recall, _ = precision_recall_curve(y_test, y_prob)
    
    plt.figure()
    plt.plot(recall, precision, color='blue', lw=2, label='Precision-Recall curve')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve (Raw1)')
    plt.legend(loc="lower left")
    plt.savefig('results/raw1/precision_recall_curve.png')
    plt.close()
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
    plt.savefig('results/raw1/learning_curve_loss.png')
    plt.close()

    # Plot Classification Error
    plt.figure()
    plt.plot(x_axis, results['validation_0']['error'], label='Train')
    plt.plot(x_axis, results['validation_1']['error'], label='Val')
    plt.legend()
    plt.ylabel('Classification Error')
    plt.xlabel('Epochs')
    plt.title('XGBoost Classification Error')
    plt.savefig('results/raw1/learning_curve_error.png')
    plt.close()
    
    print("Learning curves saved to results/raw1/learning_curve_loss.png and learning_curve_error.png")

if __name__ == '__main__':
    train_and_evaluate()
