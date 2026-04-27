import pandas as pd
from sklearn.datasets import make_classification

def generate_bot_data():
    X, y = make_classification(
        n_samples=1000, 
        n_features=10, 
        n_informative=5, 
        n_redundant=2, 
        random_state=42
    )
    df = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(10)])
    df['is_bot'] = y
    df.to_csv('data/dataset.csv', index=False)
    print("Dataset generated at data/dataset.csv")

if __name__ == '__main__':
    generate_bot_data()
