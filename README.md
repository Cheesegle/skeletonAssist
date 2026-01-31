# SkeletonAssist

A real-time hand and forearm tracking analysis tool using MediaPipe and OpenCV. It monitors physical tension and movement intensity across the arm, wrist, and fingers to help predict fatigue and lockout.

![example_image](image.png)

## Core Features
- **Stabilized Forearm Tracking**: Features a synthetic elbow joint with dedicated vector smoothing, ensuring a steady representation even during rapid wrist rotation.
- **Additive Tension Model**: Tracks "budgeted" movement intensity. High-frequency or large-amplitude motions build tension, which decays naturally during rest.
- **Smart Lockout Alerts**: A pulsing HUD warning and optional audio beep trigger when critical tension is detected (requires 2+ full metrics OR an extended single-bar hold).
- **Interactive HUD**: A premium, "glassmorphism" style dashboard with real-time settings sliders for on-the-fly calibration.

## Credits & Inspiration
This project is heavily inspired by **Viscose's Tension Management** philosophy and analysis techniques for improving physical performance and longevity.

> [!NOTE]
> **AI Code Disclaimer**: This entire project was **"vibe coded"** in collaboration with an AI assistant. While functional and aesthetically polished, it should be treated as an experimental tool.

---

## Installation

1. **Clone the repository**:
   ```powershell
   git clone https://github.com/your-username/SkeletonAssist.git
   cd SkeletonAssist
   ```

2. **Set up a Virtual Environment** (Recommended):
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```

3. **Install dependencies**:
   ```powershell
   pip install opencv-python mediapipe numpy
   ```

## Usage

1. **Activate the environment** (if not already):
   ```powershell
   .\venv\Scripts\Activate.ps1
   ```

2. **Launch the analysis tool**:
   ```powershell
   python hand_tracker.py
   ```

### Controls
- **SETTINGS Button**: Click the button at the top-right of the HUD to toggle the settings menu.
- **[Q] Key**: Safely exit the application.
- **Mouse Interaction**: 
    - Drag sliders in the settings menu to adjust sensitivities and decay rates.
    - Click the **"Beep Alert"** text to toggle auditory feedback.

## Advanced Configuration
- **Forearm Smoothing**: Fine-tune the stability of the synthetic elbow joint.
- **Tension Decay/Buildup**: Adjust the responsiveness of the fatigue prediction model.
- **Lockout Hold (s)**: Set the duration threshold (e.g., 0.7s) for single-bar lockout alerts.
