import xgboost as xgb
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, roc_curve, auc, precision_recall_curve
import matplotlib.pyplot as plt
import os

def train_and_evaluate():
    # Load dataset
    data_path = 'data/dataset.csv'
    if not os.path.exists(data_path):
        print(f"Error: Dataset not found at {data_path}. Please generate it first.")
        return

    print("Loading data...")
    df = pd.read_csv(data_path)
    X = df.drop('is_bot', axis=1)
    y = df['is_bot']

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Initialize XGBoost model
    print("Training XGBoost model...")
    model = xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
    
    # Train model
    model.fit(X_train, y_train)

    # Predictions
    print("Evaluating model...")
    y_pred = model.predict(X_test)
    
    # Metrics
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    # Save model
    os.makedirs('models', exist_ok=True)
    model.save_model('models/xgb_bot_model.json')
    print("Model saved to models/xgb_bot_model.json")

    # Generate Probabilities
    y_prob = model.predict_proba(X_test)[:, 1]

    os.makedirs('results', exist_ok=True)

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
    plt.title('Receiver Operating Characteristic')
    plt.legend(loc="lower right")
    plt.savefig('results/roc_curve.png')
    plt.close()
    print("ROC curve saved to results/roc_curve.png")

    # Plot Precision-Recall Curve
    precision, recall, _ = precision_recall_curve(y_test, y_prob)
    
    plt.figure()
    plt.plot(recall, precision, color='blue', lw=2, label='Precision-Recall curve')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.legend(loc="lower left")
    plt.savefig('results/precision_recall_curve.png')
    plt.close()
    print("Precision-Recall curve saved to results/precision_recall_curve.png")

if __name__ == '__main__':
    train_and_evaluate()
