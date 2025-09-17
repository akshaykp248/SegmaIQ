
import os
import pandas as pd
from typing import List, Dict

# === Option 1: OpenAI GPT ===
import openai

openai.api_key = os.getenv("OPENAI_API_KEY")

def generate_summary_openai(cluster_id: int, cluster_df: pd.DataFrame, feature_cols: List[str]) -> str:
    means = cluster_df[feature_cols].mean().round(2).to_dict()
    count = len(cluster_df)
    prompt = f"""
You are a business analyst. There are {count} customers in Cluster {cluster_id}.
Here are the average feature values for this cluster: {means}.
Write a concise business summary describing this customer segment and how they differ from others.
Suggest a potential marketing strategy to target them.
    """
    response = openai.ChatCompletion.create(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.6,
        max_tokens=200
    )
    return response['choices'][0]['message']['content'].strip()

# === Option 2: Local LLM with LangChain ===
from langchain.llms import Ollama

def generate_summary_local(cluster_id: int, cluster_df: pd.DataFrame, feature_cols: List[str]) -> str:
    means = cluster_df[feature_cols].mean().round(2).to_dict()
    count = len(cluster_df)
    prompt = f"""
You are analyzing customer segment Cluster {cluster_id}, which has {count} customers.
Average metrics: {means}.
Generate a concise summary describing this segment's key traits and business strategy.
    """
    llm = Ollama(model="mistral")  # or another available local model
    return llm(prompt)
