import os
import pandas as pd
import xgboost
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from utils import remove_wrist_offset

class ModelTrainer:
    def __init__(self, models_dir="app/models", random_data_path="app/random_dataset.csv"):
        self.models_dir = models_dir
        self.random_data_path = random_data_path
        
        # Path adjustments if running from different context
        if not os.path.exists(self.models_dir) and os.path.exists("models"):
            self.models_dir = "models"
            
        if not os.path.exists(self.random_data_path) and os.path.exists("random_dataset.csv"):
            self.random_data_path = "random_dataset.csv"

    def train_model(self, sign_name, data_rows):
        """
        Trains a new XGBoost model for the given sign name using the provided data rows.
        Returns the accuracy of the model.
        """
        if not data_rows:
            raise ValueError("No data rows provided for training.")

        # 1. Prepare Data
        columns = []
        for i in range(21):
            columns.extend([f'x{i}', f'y{i}', f'z{i}'])
        
        signData = pd.DataFrame(data_rows, columns=columns)
        
        # Load Random Data
        if os.path.exists(self.random_data_path):
            randomData = pd.read_csv(self.random_data_path)
        else:
            raise FileNotFoundError(f"Random dataset not found at {self.random_data_path}")

        # Normalize
        signData = remove_wrist_offset(signData)
        randomData = remove_wrist_offset(randomData)
        
        signData['target'] = 1
        randomData['target'] = 0
        
        mergedData = pd.concat([signData, randomData]).reset_index(drop=True)
        
        # 2. Train
        X = mergedData.drop(columns=['target'], errors='ignore')
        y = mergedData['target']
        feature_names = X.columns.tolist()
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, stratify=y, random_state=42)
        
        model = xgboost.XGBClassifier(use_label_encoder=False, eval_metric='logloss', n_estimators=50, max_depth=4)
        model.fit(X_train, y_train)
        
        acc = accuracy_score(y_test, model.predict(X_test))
        
        # 3. Save
        if not os.path.exists(self.models_dir):
            os.makedirs(self.models_dir)
        
        # Save with sign name
        model_path = os.path.join(self.models_dir, f"{sign_name}_model.joblib")
        features_path = os.path.join(self.models_dir, f"{sign_name}_features.joblib")
        
        joblib.dump(model, model_path)
        joblib.dump(feature_names, features_path)
        
        return acc, model_path
