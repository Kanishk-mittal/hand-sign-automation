import cv2
import mediapipe as mp
import time
import threading
from inference.sign_detector import SignDetector

class BackgroundRunner:
    def __init__(self, camera_index=0):
        self.camera_index = camera_index
        self.detector = SignDetector()
        self.running = False
        
        # MediaPipe
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False, 
            max_num_hands=1, 
            min_detection_confidence=0.5, 
            min_tracking_confidence=0.5
        )

    def run(self):
        print("Starting Background Detection... (Press Ctrl+C to stop)")
        self.running = True
        
        while self.running:
            cap = cv2.VideoCapture(self.camera_index)
            if not cap.isOpened():
                print(f"Error: Could not open camera {self.camera_index}. Retrying in 5 seconds...")
                time.sleep(5)
                continue

            print(f"Camera {self.camera_index} opened successfully.")
            
            try:
                while self.running and cap.isOpened():
                    ret, frame = cap.read()
                    if not ret:
                        print("Error: Failed to read frame. Reconnecting...")
                        break
                    
                    # Process
                    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    results = self.hands.process(rgb_frame)
                    
                    if results.multi_hand_landmarks:
                        hand_landmarks = results.multi_hand_landmarks[0]
                        
                        # Predict
                        best_sign, best_prob = self.detector.predict(hand_landmarks.landmark)
                        
                        # Execute
                        executed, msg = self.detector.process_command(best_sign, best_prob)
                        if executed:
                            print(f"[{time.strftime('%H:%M:%S')}] {msg}")
                    
                    # Small sleep to prevent CPU hogging if needed
                    time.sleep(0.01)
                    
            except KeyboardInterrupt:
                print("Stopping...")
                self.running = False
                break
            except Exception as e:
                print(f"An error occurred: {e}")
                break
            finally:
                cap.release()
                if self.running:
                    print("Camera released. Retrying connection in 2 seconds...")
                    time.sleep(2)

        print("Background Runner Stopped.")

    def stop(self):
        self.running = False
