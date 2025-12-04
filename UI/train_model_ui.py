import customtkinter as ctk
import cv2
from PIL import Image
import mediapipe as mp
import threading
from train_model.model_trainer import ModelTrainer

class TrainModelUI(ctk.CTkToplevel):
    def __init__(self, parent, camera_index=0):
        super().__init__(parent)
        self.title("Train New Hand Sign Model")
        self.geometry("1000x800")
        
        self.trainer = ModelTrainer()
        
        self.grid_columnconfigure(0, weight=1)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(1, weight=1)

        # Left Side: Camera Feed
        self.left_frame = ctk.CTkFrame(self)
        self.left_frame.grid(row=0, column=0, rowspan=3, sticky="nsew", padx=10, pady=10)
        
        self.image_label = ctk.CTkLabel(self.left_frame, text="")
        self.image_label.pack(pady=10)

        # Right Side: Controls
        self.right_frame = ctk.CTkFrame(self)
        self.right_frame.grid(row=0, column=1, sticky="nsew", padx=10, pady=10)
        
        ctk.CTkLabel(self.right_frame, text="1. Enter Sign Name", font=("Arial", 16, "bold")).pack(pady=(10, 5))
        self.entry_sign_name = ctk.CTkEntry(self.right_frame, placeholder_text="e.g., Peace")
        self.entry_sign_name.pack(pady=5)
        
        ctk.CTkLabel(self.right_frame, text="2. Record Samples", font=("Arial", 16, "bold")).pack(pady=(20, 5))
        self.lbl_count = ctk.CTkLabel(self.right_frame, text="Samples: 0/1000")
        self.lbl_count.pack(pady=5)
        
        self.btn_record = ctk.CTkButton(self.right_frame, text="Start Recording", command=self.toggle_recording)
        self.btn_record.pack(pady=5)
        
        ctk.CTkLabel(self.right_frame, text="3. Train Model", font=("Arial", 16, "bold")).pack(pady=(20, 5))
        self.btn_train = ctk.CTkButton(self.right_frame, text="Train & Save", command=self.start_training, state="disabled")
        self.btn_train.pack(pady=5)
        
        self.lbl_status = ctk.CTkLabel(self.right_frame, text="Status: Ready", text_color="gray")
        self.lbl_status.pack(pady=20)

        # Variables
        self.is_recording = False
        self.data_rows = []
        self.max_samples = 1000
        
        # MediaPipe & Camera
        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        self.hands = self.mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.5, min_tracking_confidence=0.5)
        
        self.cap = cv2.VideoCapture(camera_index)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        
        self.protocol("WM_DELETE_WINDOW", self.close_window)
        self.update_camera()

    def toggle_recording(self):
        if not self.is_recording:
            self.is_recording = True
            self.btn_record.configure(text="Stop Recording", fg_color="red")
            self.data_rows = [] # Reset
        else:
            self.is_recording = False
            self.btn_record.configure(text="Start Recording", fg_color=["#3B8ED0", "#1F6AA5"])
            if len(self.data_rows) > 0:
                self.btn_train.configure(state="normal")

    def update_camera(self):
        if not self.winfo_exists():
            return
            
        ret, frame = self.cap.read()
        if ret:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.hands.process(rgb_frame)
            
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    self.mp_drawing.draw_landmarks(frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS)
                
                # Recording Logic
                if self.is_recording and len(self.data_rows) < self.max_samples:
                    hand_landmarks = results.multi_hand_landmarks[0]
                    row = []
                    for landmark in hand_landmarks.landmark:
                        row.extend([landmark.x, landmark.y, landmark.z])
                    self.data_rows.append(row)
                    self.lbl_count.configure(text=f"Samples: {len(self.data_rows)}/{self.max_samples}")
                    
                    if len(self.data_rows) >= self.max_samples:
                        self.toggle_recording() # Auto stop
            
            # Display
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(frame_rgb)
            imgtk = ctk.CTkImage(light_image=img, dark_image=img, size=(480, 360))
            self.image_label.configure(image=imgtk)
            self.image_label.image = imgtk
            
        self.after(10, self.update_camera)

    def start_training(self):
        sign_name = self.entry_sign_name.get().strip()
        if not sign_name:
            self.lbl_status.configure(text="Error: Enter a sign name!", text_color="red")
            return
            
        self.lbl_status.configure(text="Training...", text_color="blue")
        self.btn_train.configure(state="disabled")
        
        # Run in thread to not freeze UI
        threading.Thread(target=self.train_model, args=(sign_name,), daemon=True).start()

    def train_model(self, sign_name):
        try:
            acc, model_path = self.trainer.train_model(sign_name, self.data_rows)
            self.lbl_status.configure(text=f"Success! Accuracy: {acc:.2f}. Saved as {sign_name}", text_color="green")
            
        except Exception as e:
            self.lbl_status.configure(text=f"Error: {str(e)}", text_color="red")
            print(e)
        finally:
            self.btn_train.configure(state="normal")

    def close_window(self):
        if self.cap.isOpened():
            self.cap.release()
        self.destroy()
