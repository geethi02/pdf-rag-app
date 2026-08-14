"""List the models your API key can actually use.

    python -m scripts.list_models

Google retires model names on a schedule, so a name that worked last month can
return 404 today. Run this whenever you hit
"<model> is not found for API version v1beta" and copy a working name into
your `.env`.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import get_settings  # noqa: E402


def main() -> int:
    s = get_settings()

    if s.llm_provider != "google" and s.embedding_provider != "google":
        print("This script covers the Google provider only.")
        return 0

    if not s.google_api_key:
        print("GOOGLE_API_KEY is not set. Add it to your .env file first.")
        return 1

    os.environ.setdefault("GOOGLE_API_KEY", s.google_api_key)

    try:
        import google.generativeai as genai
    except ImportError:
        print("google-generativeai is not installed. Run: pip install -r requirements.txt")
        return 1

    genai.configure(api_key=s.google_api_key)

    chat, embed = [], []
    try:
        for model in genai.list_models():
            methods = set(getattr(model, "supported_generation_methods", []) or [])
            if "embedContent" in methods:
                embed.append(model.name)
            if "generateContent" in methods:
                chat.append(model.name)
    except Exception as exc:
        print(f"Could not list models: {exc}")
        print("Check that your API key is valid and that you have internet access.")
        return 1

    print("\n=== EMBEDDING models (for EMBEDDING_MODEL) ===")
    for name in sorted(embed):
        print(f"  {name}")
    if not embed:
        print("  (none found)")

    print("\n=== CHAT models (for CHAT_MODEL) ===")
    for name in sorted(chat):
        if "flash" in name or "pro" in name:
            print(f"  {name}")

    print("\n--- Your current .env settings ---")
    print(f"  EMBEDDING_MODEL = {s.embedding_model}")
    print(f"  CHAT_MODEL      = {s.chat_model}")

    ok_embed = s.embedding_model in embed or f"models/{s.embedding_model}" in embed
    ok_chat = s.chat_model in chat or f"models/{s.chat_model}" in chat
    print(f"\n  embedding model available: {'YES' if ok_embed else 'NO — pick one from the list above'}")
    print(f"  chat model available:      {'YES' if ok_chat else 'NO — pick one from the list above'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
