# 🪖 HelmetVision — Safety Helmet Detection with YOLOv8

Real-time safety helmet detection for construction sites and workplaces, built with **YOLOv8** and deployed with a **Streamlit** web app. Upload an image, a video, or use your camera and get instant detections.

🔗 **Live Demo:** [Helmet-detection.streamlit.app](https://helmet-detection-o8zhuknehtfdizf4asel5j.streamlit.app/) <!-- replace after deploying -->

![App Screenshot](assets/Streamlit-helmet-detection.png)

---

## ✨ Features

- 🖼️ **Image detection** with side-by-side original vs. result view
- 🎬 **Video detection** with live frame preview and downloadable annotated output
- 📷 **Camera mode** to detect from a webcam snapshot
- ⚙️ Adjustable **confidence** and **IoU** thresholds
- 📊 Per-image stats: number of detections, average confidence, inference time
- ⬇️ Download annotated results

---

## 📊 Model Performance

Evaluated on the held-out test set:

| Metric | Score |
|---|---|
| Precision | **95.5%** |
| Recall | **90.8%** |
| mAP@50 | **94.4%** |
| mAP@50-95 | **68.0%** |

Validation mAP@50 reached **97.9%** at the end of training.

| Training curves | Confusion matrix |
|---|---|
| ![results](assets/results.png) | ![cm](assets/confusion_matrix.png) |

![PR Curve](assets/BoxPR_curve.png)

---

## 🧠 Training Details

| Item | Value |
|---|---|
| Model | YOLOv8s (pretrained on COCO) |
| Dataset | Safety Helmet Detection (Roboflow Universe, v3) |
| Classes | 1 (helmet) |
| Train / Val images | 2,552 / 318 |
| Epochs | 40 (early stopping patience = 8) |
| Image size | 640 × 640 |
| Batch size | 16 |
| Optimizer | AdamW (auto) |
| Hardware | Google Colab — Tesla T4 GPU |
| Framework | Ultralytics |

Training time was roughly 25 minutes on a free Colab T4.

---

## 🗂️ Project Structure

```
helmet-detection/
├── app.py              # Streamlit web app
├── best.pt             # Trained YOLOv8s weights
├── requirements.txt    # Dependencies
├── README.md
├── .gitignore
└── assets/             # Screenshots and training plots
```

---

## 🚀 Run Locally

```bash
# 1. Clone the repo
git clone https://github.com/yasmin401/helmet-detection.git
cd helmet-detection

# 2. (Optional) create a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the app
streamlit run app.py
```

Then open http://localhost:8501 in your browser.

---

## 🔁 Reproduce the Training

1. Open a new Google Colab notebook and select **Runtime → Change runtime type → T4 GPU**.
2. Install the libraries:
   ```python
   !pip install ultralytics roboflow -q
   ```
3. Download the dataset from Roboflow in **YOLOv8** format.
4. Train:
   ```python
   from ultralytics import YOLO

   model = YOLO("yolov8s.pt")
   model.train(
       data="path/to/data.yaml",
       epochs=40,
       imgsz=640,
       batch=16,
       patience=8,
       name="helmet_detection",
   )
   ```
5. Evaluate and export `runs/detect/helmet_detection/weights/best.pt`.

---

## 🛠️ Tech Stack

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- [Streamlit](https://helmet-detection-o8zhuknehtfdizf4asel5j.streamlit.app/)
- OpenCV, Pillow, NumPy
- Google Colab (training)

---

## ⚠️ Limitations

- Trained on a single class (helmet), so it does not detect missing helmets as a separate class.
- Accuracy may drop in very low light, heavy occlusion, or with very small/distant objects.
- Video processing on the free cloud tier is slow; use short clips or run locally for best speed.

## 🔮 Future Work

- Add a "no helmet" class to flag safety violations directly
- Real-time webcam streaming
- Alerts / logging for safety violations
- Export to ONNX / TensorRT for faster inference

---

## 👩‍💻 Author

**Yasmin** — Computer Science Graduate
GitHub: [@yasmin401](https://github.com/yasmin401)

## 📄 License

This project is for educational purposes. Dataset credit goes to its authors on Roboflow Universe.
