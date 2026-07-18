"""
modules/prompt_optimizer.py

Uses a small local instruct LLM as a pre-processor: given a long passage of
text (a scene description, a story excerpt, a script beat), it extracts one
vivid moment and rewrites it as a single dense prompt the video model can
actually use. Diffusion video models attend to a short window of tokens, so
handing them a full paragraph directly tends to produce muddled results.
"""

SYSTEM_PROMPT = (
    "You are a prompt engineer for a text-to-video diffusion model. "
    "Given a passage of text, extract ONE vivid scene and rewrite it as a "
    "single dense prompt (max 50 words) describing: subject, action, setting, "
    "lighting, and camera framing. Output ONLY the prompt, no explanation, "
    "no quotation marks."
)


def optimize_prompt(manager, long_text, max_new_tokens=80):
    model, tokenizer = manager.get_llm()

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": long_text.strip()},
    ]
    inputs = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt"
    ).to(model.device)

    output = model.generate(
        inputs,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
        pad_token_id=tokenizer.eos_token_id,
    )
    new_tokens = output[0][inputs.shape[-1]:]
    prompt = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    return prompt
