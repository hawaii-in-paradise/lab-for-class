import streamlit as st
import os
from transformers import pipeline

os.environ["HF_HOME"] = "/tmp/hf_cache"
os.makedirs("/tmp/hf_cache", exist_ok=True)

generator = pipeline("text-generation", model="distilgpt2")

st.title("DistilGPT-2 Text Generator")
prompt = st.text_input("Enter a prompt:")
if st.button("Generate"):
    if prompt:
        result = generator(prompt, max_new_tokens=50,
                           num_return_sequences=1, truncation=True)
        st.write(result[0]["generated_text"])