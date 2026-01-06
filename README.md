# 🫁 Pneumonia Detection using Deep Learning (CNN + Streamlit)

An end-to-end **medical image classification system** that detects **Pneumonia vs Normal** from Chest X-ray images using a **Convolutional Neural Network (CNN)** and a **Streamlit web interface**.  
The project covers the full ML pipeline — from data preprocessing and GPU-accelerated training to real-time inference via a web app.

---

## 🔍 Project Overview
Pneumonia is a serious respiratory condition where early diagnosis is critical.  
This project leverages **deep learning** to assist in identifying pneumonia patterns from chest X-ray scans, providing a fast and automated second-opinion tool.

> ⚠️ *This project is for educational and research purposes only and is not a replacement for professional medical diagnosis.*

---

## 🚀 Key Features
- ✅ Binary classification: **Pneumonia / Normal**
- 🧠 Custom **CNN architecture**
- ⚡ **GPU-accelerated training** using PyTorch (CUDA)
- 🖼️ Medical image preprocessing & normalization
- 🌐 **Streamlit-based web application**
- 📊 Confidence score for every prediction
- 🧩 Modular, GitHub-friendly project structure

---

## 📂 Dataset
**Chest X-Ray Images (Pneumonia)** – Kaggle  
🔗 https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia

**Dataset Details**
- Two classes: `NORMAL`, `PNEUMONIA`
- Medical grayscale X-ray images
- Pre-split into Train / Validation / Test
- Real-world class imbalance (handled during training)

---

## 🧠 Model Architecture
The model is a **Convolutional Neural Network (CNN)** designed specifically for medical image classification.

### Architecture Summary
- 3 × Convolutional layers (ReLU activation)
- MaxPooling for spatial downsampling
- Fully Connected layers
- Dropout for regularization
- Sigmoid output for binary classification

### Training Details
- **Loss Function:** Binary Cross Entropy with Logits  
- **Optimizer:** Adam  
- **Input Size:** 224 × 224 × 3  
- **Framework:** PyTorch (CUDA enabled)

---

## ⚡ GPU Acceleration
- Trained using **NVIDIA GTX 1650 Ti**
- CUDA-enabled PyTorch backend
- GPU handles convolution & matrix operations
- CPU handles data loading and preprocessing

> Using GPU drastically reduced training time and thermal load compared to CPU-only training.

---

## 🖥️ Web Application (Streamlit)
The trained model is deployed using **Streamlit**, allowing users to:
1. Upload a chest X-ray image
2. Run real-time inference
3. View prediction and confidence score instantly

---

## 🧪 How to Run Locally

### 1️⃣ Clone the repository
```bash
git clone https://github.com/Pandapuneeth/pneumonia-detector.git
cd pneumonia-detector


2️⃣ Install dependencies
pip install -r requirements.txt

3️⃣ Train the model
python training/train.py

4️⃣ Run the Streamlit app
streamlit run app/app.py

📸 Output

Prediction: Pneumonia / Normal

Confidence Score: Probability associated with the prediction

📈 Future Improvements

🔬 Transfer Learning (MobileNetV2 / ResNet)

🧠 Grad-CAM visual explanations

📊 Training metrics visualization

🧪 Cross-validation

☁️ Cloud deployment

👨‍💻 Author

Puneeth BJ
AIML Enthusiast | Deep Learning | Medical Imaging

🐙 GitHub: https://github.com/Pandapuneeth

💼 LinkedIn: https://www.linkedin.com/in/puneeth-b-j-037bba252

📧 Email: punachapunith5456@gmail.com

⭐ If you find this project interesting, consider giving it a star!