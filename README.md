Rock–Paper–Scissors Hand Gesture Game (AI + MediaPipe + TensorFlow)

This project uses computer vision, deep learning, and MediaPipe hand tracking to allow users to play Rock–Paper–Scissors using real hand gestures through their webcam.
A trained MobileNetV2 model classifies the gestures, and the game includes a GUI result screen and text-to-speech announcements.

⭐ Features

🎥 Real-time webcam hand detection

✋ MediaPipe-based hand landmark tracking

🤖 TensorFlow ML model for gesture classification

🧠 MobileNetV2 transfer learning

🖼️ Live display of predictions (YOU vs COMPUTER)

🔊 Text-to-speech winner announcement

🪟 Tkinter GUI showing the final results

🕹️ Works on CPU (no GPU required)

## Dataset
The dataset is located in `/rps_dataset/` and contains images of hand gestures for three classes:

- `/rps_dataset/0` → Class 0 (e.g., Rock)  
- `/rps_dataset/1` → Class 1 (e.g., Paper)  
- `/rps_dataset/2` → Class 2 (e.g., Scissors)  

There are a total of **3000+ images** organized into these three classes.

## Code
All Python code is in the `/code/` folder:

- `rpsapplication.py` → Main application to play the game  
- `rpsmodel.py` → Model code for hand gesture recognition  

## Requirements
Install required packages:

```bash
pip install -r requirements.txt
