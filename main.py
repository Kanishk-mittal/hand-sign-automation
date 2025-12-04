import customtkinter as ctk
import os
import sys
import glob
import cv2
import threading
import json
import argparse
from PIL import Image

# Add current directory to path to allow imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from UI.check_camera_ui import CheckCameraUI
from UI.train_model_ui import TrainModelUI
from UI.inference_ui import InferenceUI
from inference.background_runner import BackgroundRunner

class SettingsApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("Custom Hand Sign Detector - Settings")
        self.geometry("1000x700")
        
        # Grid Layout
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1) # Main content expands

        # --- Top Bar ---
        self.top_bar = ctk.CTkFrame(self, height=60, corner_radius=0)
        self.top_bar.grid(row=0, column=0, sticky="ew")
        
        # Title
        self.logo_label = ctk.CTkLabel(self.top_bar, text="Hand Sign Controller", font=ctk.CTkFont(size=20, weight="bold"))
        self.logo_label.pack(side="left", padx=20, pady=10)

        # Camera Controls
        self.btn_refresh_cams = ctk.CTkButton(self.top_bar, text="↻ Scan Cameras", width=140, height=32, command=self.refresh_cameras)
        self.btn_refresh_cams.pack(side="left", padx=10)
        
        self.camera_var = ctk.StringVar(value="Select Camera")
        self.camera_menu = ctk.CTkOptionMenu(self.top_bar, variable=self.camera_var, values=["No cameras found"], width=200)
        self.camera_menu.pack(side="left", padx=10)

        # Global Actions
        self.btn_inference = ctk.CTkButton(self.top_bar, text="▶ Start Detection (UI)", fg_color="green", command=self.open_inference)
        self.btn_inference.pack(side="right", padx=20)

        # --- Main Content (Model List) ---
        self.main_frame = ctk.CTkScrollableFrame(self, label_text="My Hand Signs")
        self.main_frame.grid(row=1, column=0, sticky="nsew", padx=20, pady=20)
        self.main_frame.grid_columnconfigure(1, weight=1) # Name column expands

        # --- Footer / Add Button ---
        self.footer_frame = ctk.CTkFrame(self, height=50, fg_color="transparent")
        self.footer_frame.grid(row=2, column=0, sticky="ew", padx=20, pady=(0, 20))
        
        self.btn_add_model = ctk.CTkButton(self.footer_frame, text="+ Add New Hand Sign", height=40, command=self.open_train_model)
        self.btn_add_model.pack(fill="x")
        
        self.btn_refresh_list = ctk.CTkButton(self.footer_frame, text="Refresh List", height=30, fg_color="gray", command=self.refresh_model_list)
        self.btn_refresh_list.pack(fill="x", pady=5)

        # Initialize
        self.models = []
        self.command_entries = {}
        self.refresh_cameras()
        self.refresh_model_list()

    def refresh_cameras(self):
        self.btn_refresh_cams.configure(text="Scanning...", state="disabled")
        self.camera_menu.set("Scanning...")
        threading.Thread(target=self._scan_cameras_task, daemon=True).start()

    def _scan_cameras_task(self):
        available_cams = []
        # Check first 5 indices
        for i in range(5):
            cap = cv2.VideoCapture(i)
            if cap.isOpened():
                ret, _ = cap.read()
                if ret:
                    available_cams.append(f"Camera {i}")
                cap.release()
        
        # Update UI on main thread
        self.after(0, self._update_camera_ui, available_cams)

    def _update_camera_ui(self, available_cams):
        self.btn_refresh_cams.configure(text="↻ Scan Cameras", state="normal")
        
        if available_cams:
            self.camera_menu.configure(values=available_cams)
            self.camera_menu.set(available_cams[0])
        else:
            self.camera_menu.configure(values=["No cameras found"])
            self.camera_menu.set("No cameras found")

    def refresh_model_list(self):
        # Clear existing
        for widget in self.main_frame.winfo_children():
            widget.destroy()
        self.command_entries = {}

        # Headers
        ctk.CTkLabel(self.main_frame, text="Preview", font=("Arial", 12, "bold")).grid(row=0, column=0, padx=10, pady=5)
        ctk.CTkLabel(self.main_frame, text="Sign Name", font=("Arial", 12, "bold")).grid(row=0, column=1, padx=10, pady=5, sticky="w")
        ctk.CTkLabel(self.main_frame, text="Command / Action", font=("Arial", 12, "bold")).grid(row=0, column=2, padx=10, pady=5, sticky="w")
        ctk.CTkLabel(self.main_frame, text="Actions", font=("Arial", 12, "bold")).grid(row=0, column=3, padx=10, pady=5)

        # Load Commands
        commands = {}
        cmd_path = os.path.join("app", "models", "commands.json")
        if not os.path.exists(cmd_path):
             cmd_path = os.path.join("models", "commands.json")
        
        if os.path.exists(cmd_path):
            try:
                with open(cmd_path, 'r') as f:
                    commands = json.load(f)
            except:
                pass

        # Load Models
        models_dir = os.path.join("app", "models")
        if not os.path.exists(models_dir):
            models_dir = "models"
        
        if os.path.exists(models_dir):
            model_files = glob.glob(os.path.join(models_dir, "*_model.joblib"))
            for i, model_path in enumerate(model_files):
                sign_name = os.path.basename(model_path).replace("_model.joblib", "")
                cmd = commands.get(sign_name, "")
                self.create_model_row(i+1, sign_name, model_path, cmd)

    def create_model_row(self, row, name, path, cmd):
        # 1. Image (Placeholder)
        img_placeholder = ctk.CTkLabel(self.main_frame, text="📷", width=50, height=50, fg_color="gray", corner_radius=5)
        img_placeholder.grid(row=row, column=0, padx=10, pady=5)

        # 2. Name
        lbl_name = ctk.CTkLabel(self.main_frame, text=name, font=("Arial", 14))
        lbl_name.grid(row=row, column=1, padx=10, pady=5, sticky="w")

        # 3. Command (Entry)
        entry_cmd = ctk.CTkEntry(self.main_frame, placeholder_text="e.g. volume_up")
        entry_cmd.insert(0, cmd)
        entry_cmd.grid(row=row, column=2, padx=10, pady=5, sticky="ew")
        self.command_entries[name] = entry_cmd

        # 4. Delete Button
        btn_del = ctk.CTkButton(self.main_frame, text="Delete", fg_color="red", width=60, 
                                command=lambda p=path: self.delete_model(p))
        btn_del.grid(row=row, column=3, padx=10, pady=5)

    def delete_model(self, model_path):
        try:
            os.remove(model_path)
            feat_path = model_path.replace("_model.joblib", "_features.joblib")
            if os.path.exists(feat_path):
                os.remove(feat_path)
            self.refresh_model_list()
        except Exception as e:
            print(f"Error deleting: {e}")

    def open_train_model(self):
        # Pass camera index
        idx = self.get_camera_index()
        TrainModelUI(self, camera_index=idx)

    def open_inference(self):
        # Save commands first
        commands = {}
        for name, entry in self.command_entries.items():
            cmd = entry.get().strip()
            if cmd:
                commands[name] = cmd
        
        models_dir = os.path.join("app", "models")
        if not os.path.exists(models_dir):
            models_dir = "models"
            if not os.path.exists(models_dir):
                os.makedirs(models_dir)
        
        cmd_path = os.path.join(models_dir, "commands.json")
        try:
            with open(cmd_path, 'w') as f:
                json.dump(commands, f)
        except Exception as e:
            print(f"Error saving commands: {e}")

        idx = self.get_camera_index()
        InferenceUI(self, camera_index=idx)
        
    def get_camera_index(self):
        cam_str = self.camera_var.get()
        idx = 0
        if "Camera" in cam_str:
            try:
                idx = int(cam_str.split(" ")[1])
            except:
                pass
        return idx

class LauncherApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Launcher")
        self.geometry("400x400")
        
        ctk.CTkLabel(self, text="Hand Sign Detector", font=("Arial", 20, "bold")).pack(pady=20)
        
        # Camera Selection for Background Run
        self.cam_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.cam_frame.pack(pady=10)
        ctk.CTkLabel(self.cam_frame, text="Camera Index:").pack(side="left", padx=5)
        self.entry_cam = ctk.CTkEntry(self.cam_frame, width=50)
        self.entry_cam.insert(0, "0")
        self.entry_cam.pack(side="left", padx=5)

        ctk.CTkButton(self, text="Run in Background (Headless)", height=50, command=self.run_background).pack(pady=10, padx=20, fill="x")
        ctk.CTkButton(self, text="Open Settings / Dashboard", height=50, command=self.open_settings).pack(pady=10, padx=20, fill="x")

    def run_background(self):
        try:
            idx = int(self.entry_cam.get())
        except:
            idx = 0
            
        self.destroy()
        # Run headless
        runner = BackgroundRunner(camera_index=idx)
        runner.run()

    def open_settings(self):
        self.destroy()
        app = SettingsApp()
        app.mainloop()

if __name__ == "__main__":
    ctk.set_appearance_mode("System")
    ctk.set_default_color_theme("blue")
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--background", action="store_true", help="Run in background mode immediately")
    parser.add_argument("--camera", type=int, default=0, help="Camera index to use (default: 0)")
    args = parser.parse_args()
    
    if args.background:
        runner = BackgroundRunner(camera_index=args.camera)
        runner.run()
    else:
        app = LauncherApp()
        app.mainloop()