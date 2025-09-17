
# 🧠 SegmaIQ

AI-enhanced customer segmentation using clustering, classification, and GPT-based business narrative generation.

![demo](https://raw.githubusercontent.com/yourusername/SegmaIQ/main/assets/demo.gif)  <!-- Replace with actual demo if you add -->

## 🚀 Features

- 📊 **Dynamic Clustering**: KMeans + GMM clustering on user-uploaded datasets
- 🧠 **GPT-Based Narratives**: OpenAI + optional local LLM support via LangChain
- 📈 **Classification**: Predict customer segment for unseen users
- 📥 **Streamlit App**: Upload data → get segments + insights instantly
- 🐳 **Docker-ready**: Containerized for portable deployments

---

## 🗂️ Project Structure

```
SegmaIQ/
├── app.py                 # Streamlit app
├── data/                  # Raw and processed data
├── notebooks/             # EDA, clustering, narrative modeling
├── src/                   # Modular ML pipeline
├── requirements.txt
├── Dockerfile
├── .env.example           # Sample env with OpenAI key
└── README.md
```

---

## 🧪 How to Run

1. Clone the repo & install dependencies

```bash
pip install -r requirements.txt
```

2. Add your OpenAI key

```bash
cp .env.example .env
# Paste your key in .env file
```

3. Launch Streamlit

```bash
streamlit run app.py
```

---

## 🧠 Model Details

- Clustering via `sklearn.KMeans`, `GaussianMixture`
- Classification via `RandomForestClassifier`
- Narrative via `GPT-3.5` or local model using `Ollama` + `LangChain`

---

## 📈 Sample Use Case

Upload a customer dataset → System performs clustering → GPT describes segments:

> “Cluster 1 represents high-frequency, low-spend customers — ideal for loyalty rewards.”

---

## 🌐 Coming Soon

- 📦 HuggingFace-compatible local LLMs
- 🧠 Segment drift detection over time
- 🔌 REST API for integration with CRM/ERP systems

---

## 📸 Demo Screenshots

<!-- Add screenshots/gif to /assets and update paths -->
