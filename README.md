# Smart Rehab Glove — AI-Powered Hand Recovery for Stroke Patients

An adaptive, closed-loop wearable rehabilitation orthosis built around a **See → Sense → Adjust → Protect** dual-AI architecture to prevent muscle strain, spasms, and over-stretching during post-stroke hand therapy.

## Developer
* **Hasini Thatipamula** (`CB.AI.U4AIM26018`) — B.Tech Artificial Intelligence & Data Science, Amrita Vishwa Vidyapeetham

---

## System Architecture (`See → Sense → Adjust → Protect`)
1. **See (Vision AI):** Detects target everyday objects (`detect.py`, `detect_cam.py`) and classifies 5 functional grasp taxonomies (`final.py` — *Large Diameter, Palmar Pinch, Precision Sphere, Precision Disk, Parallel Extension*) using a fine-tuned ResNet-18 model to pre-shape finger aperture before contact.
2. **Sense (Sensor Feedback):** Reads finger flexion angles via resistive Flex/Bend sensors and fingertip contact pressure via Force-Sensitive Resistors (FSRs).
3. **Adjust (Assist-as-Needed Control):** A Raspberry Pi Pico W + PCA9685 PWM driver actuates MG996R high-torque servos pulling Kevlar tendon lines along 3D-printed finger guides.
4. **Protect (Adaptive Safety Cutoff):** Continuously monitors FSR grip-force thresholds and an emergency release switch to throttle or release motor torque immediately if excessive force or muscle fatigue occurs.

---

## Repository Files
* `final.py` — PyTorch ResNet-18 V6 transfer-learning pipeline for 5-class grasp taxonomy classification.
* `detect.py` — Static image object detection and bounding-box pixel width (`W_pixel`) extraction using YOLOv8.
* `detect_cam.py` — Real-time webcam stream detection for live aperture estimation.
* `.gitignore` — Excludes heavy model weights (`*.pth`, `*.pt`), local image datasets, and Python cache files.

---

## Quick Start
1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   
## Hardware Simulation (Wokwi)
1. Open [wokwi.com](https://wokwi.com) and start a **Raspberry Pi Pico (MicroPython)** project.
2. Paste `firmware/diagram.json` into Wokwi's `diagram.json` tab and `firmware/main.py` into `main.py`.
3. Click **Start Simulation (`▶`)** to test sensor thresholds, pre-shaping angles, and automatic safety cutoffs.
