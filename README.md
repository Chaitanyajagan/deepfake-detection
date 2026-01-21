# 🕵️‍♂️ Deepfake Detection App

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=Streamlit&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Qdrant](https://img.shields.io/badge/Qdrant-Feature%20Store-333333?style=for-the-badge)

> **Secure your media integrity.** A powerful AI-based application to detect deepfake images and videos using state-of-the-art EfficientNet architectures.

---

## 📖 Table of Contents
- [Features](#-features)
- [System Architecture](#-system-architecture)
- [Supported Models](#-supported-models)
- [Installation](#-installation)
- [Usage](#-usage)
- [Project Structure](#-project-structure)
- [Contact](#-contact)

---

## 🏗️ System Architecture

![System Architecture](architecture.png)

---

## ✨ Features

- **Media Analysis**: Seamlessly process and analyze both **Images** (`.jpg`, `.png`) and **Videos** (`.mp4`).
- **Advanced Detection**: Utilizes an ensemble of **EfficientNet** variations for high-accuracy deepfake classification.
- **Vector Database Integration**: Automatically extracts and stores facial feature embeddings in a local **Qdrant** database for forensic analysis and similarity search.
- **Real-time Feedback**: Instant visual results with probability scores indicating "Real" or "Fake" status.
- **Customizable**: Adjust detection thresholds and video frame sampling to balance speed and accuracy.

## 🧠 Supported Models

Select the best architecture for your needs directly from the dashboard:

| Model Name | Description |
| :--- | :--- |
| **EfficientNetB4** | Standard EfficientNet-B4 architecture. |
| **EfficientNetB4ST** | EfficientNet-B4 with Siamese Tuning. |
| **EfficientNetAutoAttB4** | EfficientNet-B4 with Auto-Attention mechanism. |
| **EfficientNetAutoAttB4ST** | Auto-Attention B4 with Siamese Tuning. |

> **Datasets Supported:** Trained on **DFDC** (Deepfake Detection Challenge) and **FFPP** (FaceForensics++) datasets.

---

## 🛠 Installation

1.  **Clone the Repository**
    ```bash
    git clone https://github.com/Chaitanyajagan/deepfake-detection-main.git
    cd deepfake-detection-main
    ```

2.  **Set Up Environment**
    It is recommended to use a virtual environment:
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows: venv\Scripts\activate
    ```

3.  **Install Dependencies**
    ```bash
    pip install -r requirements.txt
    ```

---

## 🚀 Usage

1.  **Launch the Application**
    ```bash
    streamlit run Output.py
    ```

2.  **Navigate the Interface**
    - Open your browser to `http://localhost:8501`.
    - Toggle between **Image** or **Video** mode.
    - Upload your file to analyzing.
    - (Optional) Configure advanced settings like *Threshold* or *Frames*.
    - Click **Check for Deepfake**.

---

## 📂 Project Structure

| File/Folder | Description |
| :--- | :--- |
| `Output.py` | Main entry point for the Streamlit application. |
| `api.py` | Core prediction logic and data processing pipeline. |
| `db_utils.py` | Utilities for Qdrant vector database operations. |
| `qdrant_storage/` | Local directory storing generated feature embeddings. |
| `uploads/` | Temporary storage for user-uploaded media. |
| `requirements.txt` | Python dependency manifest. |

---

## 📬 Contact

Have questions or suggestions? Reach out!

- **👤 Chaitanya Jagan**
- 🌐 [LinkedIn Profile](https://www.linkedin.com/in/chaitanyajagan)
- 🐙 [GitHub Profile](https://github.com/Chaitanyajagan)
- 📧 [chaitanyajagan2005@gmail.com](mailto:chaitanyajagan2005@gmail.com)

---
*Built with ❤️ using Streamlit and PyTorch.*
