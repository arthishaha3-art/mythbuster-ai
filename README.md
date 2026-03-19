# 🧠 Mythbuster AI – Scientific Claim Verifier

## 📌 Project Overview
Mythbuster AI is an AI-based application that verifies scientific claims using Natural Language Processing (NLP) and transformer models. It analyzes a given claim, retrieves relevant research evidence, and classifies the claim as Supported, Refuted, or Not Enough Evidence.

---

## 🚀 Features
- 🔍 Accepts user input (scientific claim)
- 🧠 Finds relevant evidence using sentence embeddings
- 🤖 Verifies claim using transformer-based NLI model
- 📊 Displays result (Supported / Refuted / Neutral)
- 🌐 Interactive UI built with Streamlit

---

## 🛠️ Technologies Used
- Python
- NLP (Natural Language Processing)
- Sentence Transformers
- Hugging Face Transformers
- Streamlit

---

## ⚙️ How It Works
1. User enters a scientific claim  
2. System converts the claim into embeddings  
3. Finds the most similar research evidence  
4. Uses an AI model to verify the claim  
5. Displays the result  

---

## 🧪 Example
**Input:**  
Hot water cures COVID  

**Output:**  
❌ Refuted  
Evidence: Drinking hot water does not cure viral infections  

---

## ▶️ How to Run

### 1. Install dependencies
```bash
pip install streamlit transformers sentence-transformers torch

run
    streamlit run arthi_script.py
