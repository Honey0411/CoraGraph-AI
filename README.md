# CoraGraph-AI: Research Paper Classification with Graph Neural Networks

**Python · PyTorch Geometric · FastAPI · ONNX Runtime · Streamlit**

Classifies scientific papers into **7 research topics** using both the words in each paper and the **citation links** between papers. A two-layer **Graph Convolutional Network (GCN)** is compared against a **Random Forest** baseline, exported to **ONNX**, and served through a **FastAPI** backend with **Streamlit** and **HTML/CSS/JS** interfaces.


---

## Table of Contents
- [Dataset](#dataset)
- [Approach](#approach)
- [Results](#results)
- [Deployment](#deployment)
- [Project Structure](#project-structure)
- [How to Run](#how-to-run)
- [Limitations and Future Work](#limitations-and-future-work)
- [Developed By](#developed-by)

---

## Dataset

**Cora citation network**, loaded with PyTorch Geometric's `Planetoid` dataset.

| Item | Value |
|---|---|
| **Papers (nodes)** | 2,708 |
| **Citation links** | 5,278 (stored as 10,556 directed edges) |
| **Features per paper** | 1,433 (binary bag-of-words) |
| **Topics (classes)** | 7 |
| **Training papers (labelled)** | 140 |
| **Validation papers** | 500 |
| **Test papers** | 1,000 |

**The 7 topics:** Case-Based, Genetic Algorithms, Neural Networks, Probabilistic Methods, Reinforcement Learning, Rule Learning, Theory

This is a **semi-supervised** task: the model learns from only 140 labelled papers (standard Planetoid split) and uses the citation graph to classify the rest.

---

## Approach

### 1. Baseline: Random Forest
- **Features:** TF-IDF reweighting of the word features
- **Model:** Random Forest (100 trees, balanced class weights)
- **Limitation:** uses each paper's words only, with no citation information

### 2. Graph Convolutional Network (GCN)
- **Architecture:** two `GCNConv` layers (1,433 → 32 → 7) with ReLU and dropout 0.5
- **Training:** Adam optimiser (learning rate 0.01), cross-entropy loss on the 140 labelled papers
- **Early stopping:** on validation accuracy (patience 20, up to 200 epochs)
- **Key idea:** message passing, where each paper's prediction uses information from the papers it cites and is cited by

---

## Results

**Test set: 1,000 papers**

| Model | Accuracy | Macro-F1 |
|---|---|---|
| Random Forest (TF-IDF) | 58.1% | 0.570 |
| **GCN** | **79.2%** | **0.782** |

The GCN improves accuracy by about **21 percentage points**, largely from using the citation structure, which is especially useful when only 140 labelled papers are available.

---

## Deployment

### Model Export
- The trained GCN is exported to **ONNX** (`simple_gcn_cora.onnx` + `simple_gcn_cora.onnx.data`)
- Predictions run with **ONNX Runtime**, so the API does not need PyTorch to make predictions

### FastAPI Backend (`main.py`)
Includes input validation (for example, every node must have exactly 1,433 features).

| Endpoint | Method | What it does |
|---|---|---|
| `/` | GET | Opens the web interface (HTML/CSS/JS) |
| `/health` | GET | Checks the API status |
| `/info` | GET | Shows model details, inputs/outputs and class names |
| `/predict/cora_node` | POST | Predicts topics for existing Cora papers by node index |
| `/predict` | POST | Predicts topics for a custom graph (1,433 features per node, optional edges) |

### User Interfaces
- **Web interface** (`static/`): HTML/CSS/JS page served directly by the API
- **Streamlit app** (`streamlit_app.py`): explore predictions and class probabilities

---

## Project Structure

```text
CoraGraph-AI
├── cora_citation_network_classification.ipynb   # Data exploration, baseline, GCN training, ONNX export
├── main.py                                      # FastAPI backend
├── streamlit_app.py                             # Streamlit interface
├── static/                                      # HTML/CSS/JS web interface
├── simple_gcn_cora.onnx                         # Exported model
├── simple_gcn_cora.onnx.data                    # Model weights
├── data/Planetoid/Cora/                         # Cora dataset files
├── images/                                      # Screenshots
├── requirements.txt                             # Python libraries needed
└── README.md
```

---

## How to Run

**1. Install the libraries**
```bash
pip install -r requirements.txt
```

**2. Start the API**
```bash
uvicorn main:app --reload
```
Then open `http://127.0.0.1:8000` in your browser to use the web interface.

**3. (Optional) Start the Streamlit app** in a second terminal
```bash
streamlit run streamlit_app.py
```

**4. (Optional) Retrain the model**
Run the notebook from top to bottom. The last cell exports a new ONNX model.

---

## Limitations and Future Work
- **Single run:** results come from one training run; averaging over several random seeds would give a more reliable estimate
- **Custom predictions:** the `/predict` endpoint needs 1,433-dimensional word vectors in Cora's vocabulary, so it cannot yet classify a new paper from raw text
- **Other models and datasets:** try GraphSAGE or GAT, and test on the CiteSeer and PubMed datasets

---

## Developed By
**Honey Solanki** 
