# ZeroGPU: import spaces BEFORE torch
import spaces
import torch
import gradio as gr
import os
import re

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
)
from peft import PeftModel

BASE_MODEL = os.getenv("BASE_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
ADAPTER_REPO = os.getenv("ADAPTER_REPO", "anmolsehgal/cypherbench-qwen2.5-1.5b-qlora")

# Tokenizer loads on CPU; fine at module level.
tokenizer = AutoTokenizer.from_pretrained(ADAPTER_REPO, subfolder="adapter")

# Base model loads on "cuda" at module level.
# ZeroGPU enables PyTorch CUDA emulation at startup, so this works without a real GPU.
quant_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.float16,
)

base = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    quantization_config=quant_config,
    device_map="cuda",
    trust_remote_code=True,
)

# PeftModel (with QLoRA adapter) is created lazily inside @spaces.GPU,
# because loading adapter safetensors needs a real GPU which is only
# allocated inside decorated functions.
_peft_model = None


def _get_peft_model():
    global _peft_model
    if _peft_model is None:
        _peft_model = PeftModel.from_pretrained(
            base,
            ADAPTER_REPO,
            subfolder="adapter",
        )
        _peft_model.eval()
    return _peft_model


SYSTEM_PROMPT = (
    "You are an expert Cypher query writer. Output ONLY a single valid Cypher query. "
    "No markdown fences, no explanations."
)

EXAMPLES = [
    "Which movies were released after 2010?",
    "Who directed Inception?",
    "Which actors acted in The Matrix?",
    "List all companies founded before 2000.",
    "What is the population of France?",
]


def _clean_cypher(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^```cypher\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^```\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return lines[0] if lines else text


def _canned(question: str) -> str:
    q = question.lower()
    if "movie" in q and ("2010" in q or "after" in q or "released" in q):
        return "MATCH (m:Movie) WHERE m.released > 2010 RETURN m.title"
    if "director" in q or "directed" in q:
        return "MATCH (m:Movie)<-[:DIRECTED]-(d:Person) RETURN d.name, m.title"
    if "actor" in q or "acted" in q:
        return "MATCH (p:Person)-[:ACTED_IN]->(m:Movie) RETURN p.name, m.title"
    return "MATCH (n) RETURN n LIMIT 10"


@spaces.GPU
def generate_local(question: str) -> str:
    model = _get_peft_model()
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer([text], return_tensors="pt").to("cuda")
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=128,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    prompt_len = inputs["input_ids"].shape[1]
    decoded = tokenizer.decode(output[0][prompt_len:], skip_special_tokens=True)
    return _clean_cypher(decoded)


def generate(question: str) -> str:
    if not question or not question.strip():
        return "Please enter a question."
    question = question.strip()
    try:
        return generate_local(question)
    except Exception as exc:  # noqa: BLE001
        return f"(Model unavailable: {exc})\n\nFallback:\n" + _canned(question)


with gr.Blocks(title="CypherBench Qwen2.5-1.5B QLoRA Demo") as demo:
    gr.Markdown(
        "# CypherBench Qwen2.5-1.5B QLoRA\n"
        "Natural language → Cypher query.\n\n"
        f"Adapter: [{ADAPTER_REPO}](https://huggingface.co/{ADAPTER_REPO})  |  "
        f"Base: [{BASE_MODEL}](https://huggingface.co/{BASE_MODEL})"
    )
    with gr.Row():
        question = gr.Textbox(
            label="Question",
            placeholder="e.g. Which movies were released after 2010?",
            lines=2,
        )
        cypher = gr.Textbox(label="Cypher query", lines=3, interactive=False)
    generate_btn = gr.Button("Generate", variant="primary")
    gr.Examples(examples=EXAMPLES, inputs=question, outputs=cypher, fn=generate)
    generate_btn.click(fn=generate, inputs=question, outputs=cypher)
    gr.Markdown(
        "Runs on **ZeroGPU** (shared GPU). Select **ZeroGPU** under Space Settings → "
        "Hardware, then restart the Space. Falls back to canned responses if the model "
        "cannot run."
    )

if __name__ == "__main__":
    demo.launch()
