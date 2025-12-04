import customtkinter as ctk
import cv2
from PIL import Image
import mediapipe as mp

class CheckCameraUI(ctk.CTkToplevel):
    def __init__(self, parent):
        super().__init__(parent)
        self.title("Check Camera & MediaPipe")
        self.geometry("900x700")
        
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)

        # Header
        self.header = ctk.CTkLabel(self, text="Camera & Hand Detection Test", font=("Arial", 20, "bold"))
        self.header.grid(row=0, column=0, pady=10)

        # Video Feed
        self.video_frame = ctk.CTkFrame(self)
        self.video_frame.grid(row=1, column=0, padx=20, pady=10)
        
        self.image_label = ctk.CTkLabel(self.video_frame, text="")
        self.image_label.pack()

        # Controls
        self.btn_close = ctk.CTkButton(self, text="Close", command=self.close_window, fg_color="red")
        self.btn_close.grid(row=2, column=0, pady=20)

        # Initialize MediaPipe
        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        # Initialize Camera
        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        
        self.protocol("WM_DELETE_WINDOW", self.close_window)
        self.update_camera()

    def update_camera(self):
        if not self.winfo_exists():
            return
            
        ret, frame = self.cap.read()
        if ret:
            # Convert to RGB
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Process with MediaPipe
            results = self.hands.process(rgb_frame)
            
            # Draw landmarks
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    self.mp_drawing.draw_landmarks(
                        frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS)
            
            # Convert back to RGB for display (MediaPipe draws on the original image if we pass it, but we passed rgb_frame to process)
            # Actually mp_drawing draws on the image passed to it. 
            # Let's draw on 'frame' (BGR) then convert 'frame' to RGB for Tkinter.
            
            # Convert BGR to RGB for Pillow
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(frame_rgb)
            
            # Update Label
            imgtk = ctk.CTkImage(light_image=img, dark_image=img, size=(640, 480))
            self.image_label.configure(image=imgtk)
            self.image_label.image = imgtk # Keep reference
            
        self.after(10, self.update_camera)

    def close_window(self):
        if self.cap.isOpened():
            self.cap.release()
        self.destroy()
