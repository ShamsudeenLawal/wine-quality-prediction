# 🍷 Wine Quality Classification API

A production-ready machine learning API that predicts whether a wine is **“Good” or “Bad”** based on its physicochemical properties using a **K-Nearest Neighbors (KNN)** model.

---

## 📌 Overview

This project builds an end-to-end machine learning pipeline — from data preprocessing to model deployment — using the **[Wine Quality Dataset](https://storage.googleapis.com/kaggle-data-sets/4458/8204/bundle/archive.zip?X-Goog-Algorithm=GOOG4-RSA-SHA256&X-Goog-Credential=gcp-kaggle-com%40kaggle-161607.iam.gserviceaccount.com%2F20260316%2Fauto%2Fstorage%2Fgoog4_request&X-Goog-Date=20260316T073813Z&X-Goog-Expires=259200&X-Goog-SignedHeaders=host&X-Goog-Signature=2b3c48148fe413590e37a5a51aadbaf3d86253f64a889022ac05b974a96d056703e1bedd3eba386ed21ac4d5fe98a3886437641d950591910c6c09289cb84a582259d42527d1138214131af47450079760d5abfe3537c00fb7f5bfcf00f6cd7a3f449c3c15f6de939ee2bd8bcf4e063c763bc25b37098749d991911e553fdb396676e429a7434a7a24834ad7edee3e5e0e2137e5aa47777e530959c62fc85654480160923d617b38f2fceb7b2432e345772fb15a9419510411e73ca15af074ac616a78ac8e092a4f7b65e4ee7d745f554c82cf641ecb7a9a323d346809e6702b8e0597173d4abf53d1622262d65c4e31c76adf8ba97b3d05db6b47a5f7737f18)**.

Wine quality scores (originally ranging from **3 to 8**) are transformed into a **binary classification problem**:

- **Good wine (1):** Quality ≥ 7  
- **Bad wine (0):** Quality < 7  

The trained model is deployed using **FastAPI**, enabling real-time and batch predictions via a REST API.

---

## 🚀 Key Features

- ✅ K-Nearest Neighbors (KNN) classification model  
- ✅ RESTful API built with FastAPI  
- ✅ Batch prediction support  
- ✅ End-to-end ML pipeline (data → training → deployment)  
- ✅ Simple client script for testing inference  
- ✅ Clean, modular, and production-ready structure  

---

## 📊 Model Performance

| Metric    | Value            |
|----------|------------------|
| Algorithm | KNN              |
| Task      | Binary Classification |
| Accuracy  | **87.99%**       |

---

## 🎯 Target Mapping

| Original Quality | Class Label |
|------------------|------------|
| ≥ 7              | Good (1)   |
| < 7              | Bad (0)    |

---

## 📂 Input Features

The model expects the following **11 physicochemical features**:

- fixed_acidity  
- volatile_acidity  
- citric_acid  
- residual_sugar  
- chlorides  
- free_sulfur_dioxide  
- total_sulfur_dioxide  
- density  
- pH  
- sulphates  
- alcohol  

---

## ⚙️ Running the API

### 1. Start the FastAPI Server

```bash
uvicorn app.main:app --reload
```
Once started, the API will typically be available at:

http://127.0.0.1:8000

### 📡 API Endpoints
#### 🔹 Health Check

```GET /```

Check if the API is running.

Response
{
  "message": "Your model is live, you can now make predictions."
}
#### 🔹 Predict Wine Quality

```POST /predict```

Send one or more wine samples for classification.

Request Body
```json
{
  "wine": [
    [7.4, 0.7, 0.0, 1.9, 0.076, 11.0, 34.0, 0.9978, 3.51, 0.56, 9.4]
  ]
}
```
Response
```json
{
  "predictions": ["Bad"]
}
```

### 🧪 Client-Side Inference

#### A sample script (client.py) is provided to simulate real-world API usage.

#### ▶️ Run the Client
```bash
python client.py
```
#### 🔄 What It Does
- Loads test data from CSV files
- Converts features into API-compatible format
- Sends a request to the /predict endpoint
- Receives predictions from the API
- Merges predictions with original data
- Saves results to a new CSV file

## 🧱 Project Structure
```
├── app/
│
│ ├── main.py
│ │ # FastAPI application entry point
│
│ └── models/
│ # Production-ready trained model pipeline
│
├── models/
│ # Model artifacts from experimentation
│ # (moved into app/ for deployment)
│
├── data/
│ # Raw and processed dataset files
│
├── client.py
│ # Script for testing API predictions
│
├── notebook.ipynb
│ # Model development and experimentation
│
├── eda_utils.py
│ # Helper functions for exploratory data analysis
│
├── requirements.txt
│ # Production dependencies
│
├── requirements-dev.txt
│ # Development dependencies
│
├── Dockerfile
│ # Containerization setup
│
└── README.md
    # Project documentation
```
---

### 📌 Notes

- The `models/` directory at the root is used during experimentation.
- For deployment, model artifacts are moved into `app/models/` so they can be easily loaded by the FastAPI service.
- The project supports both **local development** and **containerized deployment** using Docker.

---



