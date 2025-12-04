import os
import glob
import joblib
import pandas as pd
import json
import time
import subprocess
import threading
from utils import remove_wrist_offset

class SignDetector:
    def __init__(self, models_dir="app/models", cooldown=2.0):
        self.models_dir = models_dir
        self.cooldown = cooldown
        self.models = []
        self.commands = {}
        self.last_execution_time = 0
        
        # Path adjustments
        if not os.path.exists(self.models_dir) and os.path.exists("models"):
            self.models_dir = "models"
            
        self.load_models()
        self.load_commands()

    def load_models(self):
        if not os.path.exists(self.models_dir):
             print(f"Models directory not found: {self.models_dir}")
             return

        model_files = glob.glob(os.path.join(self.models_dir, "*_model.joblib"))
        self.models = []
        
        for model_path in model_files:
            try:
                sign_name = os.path.basename(model_path).replace("_model.joblib", "")
                features_path = model_path.replace("_model.joblib", "_features.joblib")
                
                if os.path.exists(features_path):
                    model = joblib.load(model_path)
                    features = joblib.load(features_path)
                    self.models.append({
                        "name": sign_name,
                        "model": model,
                        "features": features
                    })
                    print(f"Loaded model: {sign_name}")
            except Exception as e:
                print(f"Failed to load {model_path}: {e}")

    def load_commands(self):
        cmd_path = os.path.join(self.models_dir, "commands.json")
        if os.path.exists(cmd_path):
            try:
                with open(cmd_path, 'r') as f:
                    self.commands = json.load(f)
                print(f"Loaded commands: {self.commands}")
            except Exception as e:
                print(f"Error loading commands: {e}")

    def predict(self, landmarks):
        """
        Takes raw landmarks (list of objects with x, y, z),
        normalizes them, and runs against all loaded models.
        Returns (best_sign_name, probability).
        """
        if not self.models:
            return "No Models", 0.0

        # Prepare Data
        row = []
        for landmark in landmarks:
            row.extend([landmark.x, landmark.y, landmark.z])
        
        columns = []
        for i in range(21):
            columns.extend([f'x{i}', f'y{i}', f'z{i}'])
        
        df_input = pd.DataFrame([row], columns=columns)
        df_norm = remove_wrist_offset(df_input)
        
        best_sign = "No Sign"
        best_prob = 0.0
        
        for m in self.models:
            try:
                # Align features
                X_input = df_norm.reindex(columns=m["features"]).fillna(0)
                # Predict
                prob = m["model"].predict_proba(X_input)[0][1]
                
                if prob > 0.7 and prob > best_prob:
                    best_prob = prob
                    best_sign = m["name"]
            except Exception:
                pass
                
        return best_sign, best_prob

    def process_command(self, sign_name, probability):
        """
        Checks if a command should be executed for the detected sign.
        Returns (executed_bool, message).
        """
        if probability > 0.8:
            current_time = time.time()
            if sign_name in self.commands and (current_time - self.last_execution_time > self.cooldown):
                command = self.commands[sign_name]
                self.last_execution_time = current_time
                threading.Thread(target=self._run_command, args=(command,)).start()
                return True, f"Executed: {command}"
        return False, ""

    def _run_command(self, command):
        try:
            subprocess.run(command, shell=True)
        except Exception as e:
            print(f"Error executing command '{command}': {e}")
