"""Gemini API client for the segmented narration workflow."""
import requests


def generate_narration(api_key, content, thinking_level, max_output_tokens):
    level = thinking_level.upper()
    if level not in ("MINIMAL", "LOW", "MEDIUM", "HIGH", "XHIGH"):
        raise ValueError("Unsupported Helium thinking level")
    parts = []
    for item in content:
        if item["type"] == "text":
            parts.append({"text": item["text"]})
        else:
            prefix, data = item["image_url"]["url"].split(",", 1)
            if prefix != "data:image/jpeg;base64":
                raise ValueError("Expected an inline JPEG sequence image")
            parts.append({"inlineData": {"mimeType": "image/jpeg", "data": data}})
    response = requests.post(
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-helium:generateContent",
        headers={"x-goog-api-key": api_key},
        json={
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {
                "thinkingConfig": {"thinkingLevel": level},
                "maxOutputTokens": min(65536, max(1, int(max_output_tokens))),
            },
        },
        timeout=300,
    )
    response.raise_for_status()
    candidate = (response.json().get("candidates") or [{}])[0]
    if candidate.get("finishReason") == "MAX_TOKENS":
        raise ValueError("Helium narration was truncated. Increase max output tokens.")
    answer = candidate.get("content", {}).get("parts", [])
    return "".join(p.get("text", "") for p in answer if not p.get("thought")).strip()
