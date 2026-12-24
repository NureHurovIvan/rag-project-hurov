"""Unified LLM client supporting Google AI Studio (Gemini Flash) and local Ollama."""

from __future__ import annotations

import os


def generate_answer(
    prompt: str,
    provider: str = "gemini",
    model_name: str = "gemini-2.0-flash",
    temperature: float = 0.2,
) -> str:
    if provider == "gemini":
        from google import genai
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise EnvironmentError("GEMINI_API_KEY environment variable is not set.")
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config={"temperature": temperature},
        )
        return response.text or ""
    if provider == "ollama":
        import ollama
        res = ollama.chat(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": temperature},
        )
        return res["message"]["content"]
    raise ValueError(f"Unsupported provider: {provider}")
