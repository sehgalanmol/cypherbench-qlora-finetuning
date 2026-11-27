"""FastAPI service: natural language -> Cypher query using the CypherBench QLoRA adapter.

Endpoints:
- POST /query  { "question": "...", "graph_schema": "..." } -> { "cypher": "..." }
- GET  /health -> service status

The QLoRA adapter (anmolsehgal/cypherbench-qwen2.5-1.5b-qlora) loads lazily on the
first request. If torch/transformers/peft/bitsandbytes are unavailable or model
loading fails, the service falls back to canned responses so the API stays reachable.
"""

from __future__ import annotations

import os
import re
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

APP_TITLE = "CypherBench Qwen2.5-1.5B QLoRA - NL to Cypher"
APP_DESCRIPTION = "Convert natural language questions into Cypher queries."
ADAPTER_REPO = os.getenv("ADAPTER_REPO", "anmolsehgal/cypherbench-qwen2.5-1.5b-qlora")
BASE_MODEL = os.getenv("BASE_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
ADAPTER_SUBFOLDER = os.getenv("ADAPTER_SUBFOLDER", "adapter")

SYSTEM_PROMPT = (
    "You are an expert Cypher query writer. Given a natural language question and an "
    "optional graph schema, output ONLY a single valid Cypher query. Do not include "
    "markdown fences, explanations, or any text besides the Cypher query."
)

app = FastAPI(title=APP_TITLE, description=APP_DESCRIPTION)


class QueryRequest(BaseModel):
    question: str = Field(..., description="Natural language question")
    graph_schema: Optional[str] = Field(
        None, description="Optional graph schema hint to guide query generation"
    )


class QueryResponse(BaseModel):
    cypher: str
    model: str = BASE_MODEL
    adapter: str = ADAPTER_REPO


class Model:
    """Lazy-loaded model wrapper with a canned fallback."""

    def __init__(self) -> None:
        self._tokenizer = None
        self._model = None
        self._ready = False
        self._error: Optional[str] = None

    def _load(self) -> None:
        if self._ready or self._error is not None:
            return
        try:
            import torch  # noqa: F401
            from transformers import (
                AutoTokenizer,
                AutoModelForCausalLM,
                BitsAndBytesConfig,
            )
            from peft import PeftModel

            quant_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16,
            )

            tokenizer = AutoTokenizer.from_pretrained(
                ADAPTER_REPO, subfolder=ADAPTER_SUBFOLDER
            )
            base = AutoModelForCausalLM.from_pretrained(
                BASE_MODEL,
                quantization_config=quant_config,
                device_map="auto",
                trust_remote_code=True,
            )
            model = PeftModel.from_pretrained(
                base, ADAPTER_REPO, subfolder=ADAPTER_SUBFOLDER
            )
            model.eval()

            self._tokenizer = tokenizer
            self._model = model
            self._ready = True
        except Exception as exc:  # noqa: BLE001
            self._error = str(exc)

    def generate(self, question: str, graph_schema: Optional[str] = None) -> str:
        self._load()
        if self._ready:
            return self._generate_with_model(question, graph_schema)
        return self._canned(question)

    def _generate_with_model(
        self, question: str, graph_schema: Optional[str]
    ) -> str:
        import torch

        user_prompt = question
        if graph_schema:
            user_prompt = f"Graph schema:\n{graph_schema}\n\nQuestion: {question}"

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]

        text = self._tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self._tokenizer([text], return_tensors="pt").to(self._model.device)

        with torch.no_grad():
            output = self._model.generate(
                **inputs,
                max_new_tokens=128,
                do_sample=False,
                pad_token_id=self._tokenizer.pad_token_id,
                eos_token_id=self._tokenizer.eos_token_id,
            )

        prompt_len = inputs["input_ids"].shape[1]
        generated = output[0][prompt_len:]
        decoded = self._tokenizer.decode(generated, skip_special_tokens=True)
        return self._clean(decoded)

    @staticmethod
    def _clean(text: str) -> str:
        text = text.strip()
        text = re.sub(r"^```cypher\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"^```\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
        # Keep only the first statement-like line if extra text leaked in.
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        if lines:
            return lines[0]
        return text

    @staticmethod
    def _canned(question: str) -> str:
        q = question.lower()
        if "movie" in q and ("2010" in q or "after" in q or "released" in q):
            return "MATCH (m:Movie) WHERE m.released > 2010 RETURN m.title"
        if "director" in q or "directed" in q:
            return "MATCH (m:Movie)<-[:DIRECTED]-(d:Person) RETURN d.name, m.title"
        if "actor" in q or "acted" in q:
            return "MATCH (p:Person)-[:ACTED_IN]->(m:Movie) RETURN p.name, m.title"
        if "graph" in q or "schema" in q:
            return "CALL db.schema()"
        return "MATCH (n) RETURN n LIMIT 10"

    @property
    def ready(self) -> bool:
        self._load()
        return self._ready

    @property
    def error(self) -> Optional[str]:
        return self._error


model = Model()


@app.get("/health", tags=["status"])
def health():
    return {
        "status": "ok",
        "model_ready": model.ready,
        "base_model": BASE_MODEL,
        "adapter": ADAPTER_REPO,
        "load_error": model.error,
    }


@app.post("/query", response_model=QueryResponse, tags=["inference"])
def cypher_query(request: QueryRequest):
    if not request.question or not request.question.strip():
        raise HTTPException(status_code=400, detail="question is required")
    cypher = model.generate(request.question.strip(), request.graph_schema)
    return QueryResponse(cypher=cypher)
