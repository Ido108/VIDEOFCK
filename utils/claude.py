"""Claude narration options shared by the Gradio form and the Messages client."""

MODELS = {"Claude Opus 5.6": "claude-opus-5-6", "Claude Sonnet 5.6": "claude-sonnet-5-6"}
EFFORTS = ("low", "medium", "high", "xhigh", "max")


def generate_claude_narration(client, model_choice, messages, level="medium", max_output_tokens=8192):
    if model_choice == "Claude":
        options = dict(model="claude-3-5-sonnet-20241022", max_tokens=2000, temperature=0.7)
    else:
        if level not in EFFORTS:
            raise ValueError("Unsupported Claude effort")
        options = dict(model=MODELS[model_choice], max_tokens=min(128000, max(1, int(max_output_tokens))),
                       extra_body={"thinking": {"type": "adaptive"}, "output_config": {"effort": level}})
    response = client.messages.create(messages=messages, **options)
    if getattr(response, "stop_reason", None) == "max_tokens":
        raise ValueError("Claude narration truncated at the token limit")
    return "".join(block.text for block in response.content if block.type == "text").strip()
