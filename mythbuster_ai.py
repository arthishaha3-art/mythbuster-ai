import streamlit as st
from sentence_transformers import SentenceTransformer, util
from transformers import pipeline
import numpy as np

st.title("🧠 Mythbuster AI - Scientific Claim Verifier")

# ✅ Load models (cache to avoid reload)
@st.cache_resource
def load_models():
    embed_model = SentenceTransformer('all-MiniLM-L6-v2')
    
    classifier = pipeline(
        "text-classification",
        model="valhalla/distilbart-mnli-12-1"
    )
    
    return embed_model, classifier

embed_model, classifier = load_models()

# ✅ Sample research data
papers = [
    "COVID-19 vaccines are effective in preventing severe illness.",
    "Drinking hot water does not cure viral infections.",
    "Machine learning improves disease prediction accuracy.",
    "Vaccines are generally safe with mild side effects.",
    "Regular exercise improves overall health."
]

# Convert papers to embeddings
paper_embeddings = embed_model.encode(papers, convert_to_tensor=True)

# ✅ UI Input
claim = st.text_input("Enter a scientific claim:")

# ✅ Button action
if st.button("Verify Claim"):
    
    if claim.strip() == "":
        st.warning("⚠️ Please enter a claim")
    
    else:
        # Step 1: Find similar evidence
        claim_embedding = embed_model.encode(claim, convert_to_tensor=True)
        scores = util.cos_sim(claim_embedding, paper_embeddings)
        best_idx = np.argmax(scores)
        evidence = papers[best_idx]

        # Step 2: Verify using AI model
        result = classifier(f"{claim} </s></s> {evidence}")
        label = result[0]['label']

        # Step 3: Convert to human-readable output
        if label == "ENTAILMENT":
            verdict = "SUPPORTED ✅"
        elif label == "CONTRADICTION":
            verdict = "REFUTED ❌"
        else:
            verdict = "NOT ENOUGH EVIDENCE ⚠️"

        # ✅ Output
        st.success(f"Result: {verdict}")
        st.info(f"Evidence: {evidence}")