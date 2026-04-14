# 🎯 Smart Attendance System

![Python](https://img.shields.io/badge/Python-3.13-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8-green)
![DeepFace](https://img.shields.io/badge/DeepFace-0.0.79-orange)
![Flask](https://img.shields.io/badge/Flask-3.0-red)

A real-time smart attendance system using Python,
OpenCV, and DeepFace with 98% face recognition
accuracy and unknown face alert system.

## ✨ Features
- ✅ Real-time face detection via webcam
- ✅ Face recognition using Facenet512 (98% accuracy)
- ✅ Automatic CSV attendance logging
- ✅ Unknown face detection + photo capture
- ✅ Duplicate entry prevention
- ✅ FPS counter and live face count
- ✅ Web dashboard (Flask) — In Progress

## 🛠️ Tech Stack
| Technology | Purpose |
|------------|---------|
| Python 3.13 | Core language |
| OpenCV 4.8 | Face detection + webcam |
| DeepFace | Face recognition |
| Facenet512 | Recognition model (98% accuracy) |
| Flask | Web dashboard |
| CSV | Attendance logging |

## ⚙️ Installation

### 1. Clone repository
\`\`\`bash
git clone https://github.com/yourusername/AttendanceSys.git
cd AttendanceSys
\`\`\`

### 2. Create virtual environment
\`\`\`bash
python3 -m venv venv
source venv/bin/activate
\`\`\`

### 3. Install dependencies
\`\`\`bash
pip install -r requirements.txt
\`\`\`

### 4. Add known faces
\`\`\`
Add photos to known_faces/ folder
Name format: PersonName.png
Example: Ayush.png
\`\`\`

### 5. Run system
\`\`\`bash
cd src
python3 main.py
\`\`\`

## 🎮 Controls
| Key | Action |
|-----|--------|
| Q | Quit system |

## 📁 Project Structure
\`\`\`
AttendanceSys/
├── known_faces/     → Store face photos here
├── unknown_faces/   → Unknown alerts saved here
├── attendance/      → CSV logs saved here
├── src/
│   ├── main.py      → Main system
│   ├── utils.py     → Helper functions
│   └── dashboard.py → Web dashboard
└── requirements.txt
\`\`\`

## 🧠 How It Works
\`\`\`
1. Load known face photos from known_faces/
2. Start webcam feed
3. Detect faces using Haar Cascade (OpenCV)
4. Every 60 frames → recognize using DeepFace
5. Match found  → log to CSV, show green box
6. No match     → save photo, show red alert
7. View results → Web dashboard at localhost:5000
\`\`\`

## ⚙️ Key Parameters
| Parameter | Value | Effect |
|-----------|-------|--------|
| scaleFactor | 1.1 | 10% image reduction per scan |
| minNeighbors | 8 | Confirmation threshold |
| THRESHOLD | 0.4 | Recognition confidence |
| MODEL | Facenet512 | 98% accuracy |

## 🔮 Roadmap
- [x] Real-time face detection
- [x] Face recognition
- [x] CSV logging
- [x] Unknown face alerts
- [ ] Web dashboard UI
- [ ] Email reports
- [ ] Multiple camera support
- [ ] Mobile app

## 👨‍💻 Author
Ayush Gupta
[LinkedIn](https://linkedin.com/in/yourprofile) |
[GitHub](https://github.com/yourusername)