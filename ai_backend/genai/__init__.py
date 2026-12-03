"""
GenAI Package
=============
Two Generative-AI capabilities layered on top of the provider-agnostic llm_engine:

  1. Clinical AI Chatbot            -> genai.chatbot
  2. Prompt Engineering/Optimization -> genai.prompt_registry, genai.prompt_optimizer

FastAPI routes live in genai.api (mounted from main.py).
"""
