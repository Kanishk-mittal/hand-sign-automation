# Custom Hand Sign Detector

This project allows you to create and detect custom hand signs using your webcam. You can train models for different signs and associate them with commands that get executed upon detection.

## Features

*   **Train Custom Models:** Easily train a machine learning model for any hand sign you want.
*   **Real-time Detection:** Runs smoothly to detect trained hand signs from a live webcam feed.
*   **Command Execution:** Assign custom shell commands to each hand sign.
*   **User-Friendly GUI:** A simple interface to manage your signs, train new models, and run detection.
*   **Headless Mode:** Can run in the background without the GUI for a lightweight footprint.

## Setup

Follow these steps to get the project running on your local machine.

### 1. Clone the Repository

```bash
git clone https://github.com/Kanishk-mittal/hand-sign-automation.git
cd hand-sign-automation
```

### 2. Create a Virtual Environment

It's recommended to use a virtual environment to keep dependencies isolated.

```bash
# For Linux/macOS
python3 -m venv .venv
source .venv/bin/activate

# For Windows
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install Dependencies

Install all the required Python packages using the `requirements.txt` file.

```bash
pip install -r requirements.txt
```

## How to Run

### With the Graphical User Interface (Recommended)

To launch the main application with its full GUI, run:

```bash
python main.py
```

This will open a launcher window where you can either:
*   **Open Settings / Dashboard:** Manage your signs, train new ones, and start detection from the main UI.
*   **Run in Background:** Start the detection immediately in headless mode.

### Headless (Background) Mode

To run the hand sign detection in the background without any UI, use the `--background` flag.

```bash
python main.py --background
```

You can also specify a camera index if you have multiple webcams:

```bash
# Use the second camera (index 1)
python main.py --background --camera 1
```

## How to Use the Application

1.  **Launch the app** by running `python main.py`.
2.  Click **"Open Settings / Dashboard"**.
3.  **Add a New Sign:**
    *   Click the **"+ Add New Hand Sign"** button.
    *   Enter a name for your sign (e.g., "thumbs_up").
    *   Click **"Start Recording"** and make your hand sign in front of the camera. The app will collect data points.
    *   Once enough data is collected, click **"Train Model"**.
4.  **Assign a Command:**
    *   After training, your new sign will appear in the list on the main dashboard.
    *   In the "Command / Action" text box next to your sign, enter a command (e.g., `echo "Hello World"`).
5.  **Start Detection:**
    *   Click the **"▶ Start Detection (UI)"** button.
    *   A new window will show your camera feed. When you make a trained hand sign, the associated command will be executed.

## Project Structure

```
.
├── UI/               # GUI components built with CustomTkinter
├── inference/        # Logic for real-time sign detection
├── models/           # Saved machine learning models and commands
├── train_model/      # Scripts for training new sign models
├── main.py           # Main entry point for the application
├── requirements.txt  # Project dependencies
└── utils.py          # Utility functions
```
