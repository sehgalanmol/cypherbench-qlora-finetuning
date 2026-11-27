# CypherBench QLoRA Finetuning

Natural-language-to-Cypher query generation fine-tuned on the [CypherBench](https://huggingface.co/datasets/megagonlabs/cypherbench) benchmark using QLoRA.

## Fine-tuned model (Hugging Face)

The trained LoRA adapter is hosted on the Hugging Face Hub:

**[anmolsehgal/cypherbench-qwen2.5-1.5b-qlora](https://huggingface.co/anmolsehgal/cypherbench-qwen2.5-1.5b-qlora)**

This repository contains the LoRA adapter only (not the full base model).

- **Base model:** [Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)
- **Method:** QLoRA (4-bit NF4, double quantization, FP16 compute)
- **Task:** Natural language question → Cypher query
- **Adapter format:** Safetensors

## Demo (Hugging Face Space)

A Gradio demo Space is available for trying the model:

**[CypherBench Qwen2.5-1.5B QLoRA Demo](https://huggingface.co/spaces/anmolsehgal/cypherbench-qwen2.5-1.5b-qlora-demo)** *(create the Space and link it here)*

The Space calls a deployed FastAPI inference service (see [Deployment](#deployment)) or loads the adapter directly.

## Evaluation results

Evaluated on a 100-sample pilot subset of the official CypherBench test split:

| Model   | Samples | Exact Match (%) | Normalized EM (%) | BLEU | ROUGE-L | chrF | Syntax Sanity (%) | Avg Predicted Tokens | Clause F1 |
|:--------|--------:|------------------:|------------------:|-----:|--------:|-----:|------------------:|-----------------------:|----------:|
| base    | 100     | 0                 | 0                 | 20.74 | 0.3929  | 46.03 | 99                | 15.73                  | nan       |
| tuned   | 100     | 52                | 52                | 92.33 | 0.957   | 94.00 | 99                | 15.04                  | 0.9917    |

Per-graph Exact Match (tuned):

| graph               | Samples | Tuned EM (%) |
|:--------------------|--------:|-------------:|
| company             | 14      | 28.57        |
| fictional_character | 15      | 73.33        |
| flight_accident     | 12      | 66.67        |
| geography           | 14      | 50.00        |
| movie               | 17      | 52.94        |
| nba                 | 10      | 80.00        |
| politics            | 18      | 27.78        |

Metrics do not establish query execution correctness. Official execution metrics (EX, Executable Rate, PSJS) were not calculated.

See `evaluation_metrics.json` and `per_graph_metrics.csv` in the model repository for machine-readable results.

## Loading the adapter

```python
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

base_model = "Qwen/Qwen2.5-1.5B-Instruct"
adapter_repo = "anmolsehgal/cypherbench-qwen2.5-1.5b-qlora"

quant_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.float16,
)

tokenizer = AutoTokenizer.from_pretrained(adapter_repo, subfolder="adapter")

base = AutoModelForCausalLM.from_pretrained(
    base_model,
    quantization_config=quant_config,
    device_map="auto",
)

model = PeftModel.from_pretrained(base, adapter_repo, subfolder="adapter")
```

## FastAPI inference service

Run a REST service that takes natural language and returns a Cypher query:

```bash
cd fastapi
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000
```

### API

`POST /query`

Request:
```json
{
  "question": "Which movies were released after 2010?",
  "graph_schema": "optional schema hint"
}
```

Response:
```json
{
  "cypher": "MATCH (m:Movie) WHERE m.released > 2010 RETURN m.title"
}
```

`GET /health` returns service status.

### Example curl

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question":"Who directed Inception?"}'
```

The FastAPI code lives in [`fastapi/main.py`](fastapi/main.py). The model loads lazily on the first request; if heavy dependencies (torch/transformers/peft/bitsandbytes) or a GPU are unavailable, the service falls back to a canned response so the API stays reachable.

## Deployment

Deploy the FastAPI service anywhere that runs containers (e.g. Hugging Face Spaces SDK, Fly.io, Railway, Render, AWS App Runner, Google Cloud Run). See [`Dockerfile`](Dockerfile) for a container build.

A Hugging Face Space demo (`space/`) calls this service via the `FASTAPI_URL` environment variable, falling back to loading the adapter directly when the URL is not set.

## Repository layout

```
README.md              # this file
fastapi/main.py        # NL -> Cypher FastAPI service
fastapi/requirements.txt
Dockerfile             # container build for the FastAPI service
space/app.py           # Gradio HF Space demo
space/README.md        # Space model card
```

## License

The adapter weights are derived from Qwen2.5-1.5B-Instruct. Please respect the [Qwen license](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) and the CypherBench dataset terms.
