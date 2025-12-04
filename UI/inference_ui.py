import customtkinter as ctk
import cv2
from PIL import Image
import mediapipe as mp
from inference.sign_detector import SignDetector

class InferenceUI(ctk.CTkToplevel):
    def __init__(self, parent, camera_index=0):
        super().__init__(parent)
        self.title("Real-time Sign Detection")
        self.geometry("900x700")
        
        self.label = ctk.CTkLabel(self, text="Detecting Signs...", font=("Arial", 20))
        self.label.pack(pady=10)
        
        self.image_label = ctk.CTkLabel(self, text="")
        self.image_label.pack()
        
        self.result_label = ctk.CTkLabel(self, text="No Sign Detected", font=("Arial", 24, "bold"), text_color="gray")
        self.result_label.pack(pady=20)

        # Logic
        self.detector = SignDetector()
        
        # MediaPipe
        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        self.hands = self.mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.5, min_tracking_confidence=0.5)
        
        self.cap = cv2.VideoCapture(camera_index)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        
        self.protocol("WM_DELETE_WINDOW", self.close_window)
        self.update_camera()

    def update_camera(self):
        if not self.winfo_exists():
            return
            
        ret, frame = self.cap.read()
        if ret:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.hands.process(rgb_frame)
            
            best_sign = "No Sign"
            best_prob = 0.0
            
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    self.mp_drawing.draw_landmarks(frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS)
                
                # Prediction Logic
                hand_landmarks = results.multi_hand_landmarks[0]
                best_sign, best_prob = self.detector.predict(hand_landmarks.landmark)
                
            # Update UI
            if best_prob > 0.7:
                display_text = f"{best_sign} ({best_prob:.2f})"
                color = "green"
                
                # Execute Command
                executed, msg = self.detector.process_command(best_sign, best_prob)
                if executed:
                    display_text += " -> Executed!"
                    color = "blue"

                self.result_label.configure(text=display_text, text_color=color)
                cv2.putText(frame, display_text, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            else:
                self.result_label.configure(text="No Sign Detected", text_color="gray")

            # Display
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(frame_rgb)
            imgtk = ctk.CTkImage(light_image=img, dark_image=img, size=(640, 480))
            self.image_label.configure(image=imgtk)
            self.image_label.image = imgtk
            
        self.after(10, self.update_camera)

    def close_window(self):
        if self.cap.isOpened():
            self.cap.release()
        self.destroy()
