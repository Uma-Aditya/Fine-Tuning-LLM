# Fine-Tuning Phi-3 Mini with LoRA for JSON Extraction

A Google Colab workflow for parameter-efficient fine-tuning (QLoRA) of `unsloth/Phi-3-mini-4k-instruct-bnb-4bit` on a 500-example product specification dataset (`json_extraction_dataset_500.json`), followed by inference testing and 4-bit GGUF (`q4_k_m`) model export.

## Overview

This repository demonstrates how to fine-tune a 4-bit quantized Phi-3 Mini instruction model using Unsloth and Hugging Face `TRL` (`SFTTrainer`) to extract structured JSON fields (`product_name`, `price`, `specs`) from unstructured product descriptions, and export the resulting model in GGUF format for local inference tools.

## Features

- **4-Bit Quantized Base Model:** Loads `unsloth/Phi-3-mini-4k-instruct-bnb-4bit` with `FastLanguageModel` (`max_seq_length = 2048`).
- **LoRA Configuration:** Applies LoRA adapters (`r = 64`, `lora_alpha = 128`, `lora_dropout = 0`) across attention and MLP projection layers (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`).
- **Supervised Fine-Tuning:** Trains for 3 epochs using `trl.SFTTrainer` with `fp16`/`bf16` auto-detection and `adamw_8bit`.
- **GGUF Export:** Exports the fine-tuned model with `q4_k_m` quantization via `model.save_pretrained_gguf` and triggers a Colab file download.

## Technology Stack

- **Language:** Python (Jupyter Notebook)
- **Libraries Used in Notebook:** `unsloth`, `trl`, `peft`, `accelerate`, `bitsandbytes`, `torch`, `transformers`, `datasets`
- **Base Model:** `unsloth/Phi-3-mini-4k-instruct-bnb-4bit` (Hugging Face)
- **Environment:** Google Colab (CUDA GPU, e.g., T4)

## Project Folder Structure

```text
Fine-Tuning-LLM/
├── LORA_Fine_Tuning.ipynb            # 12-cell Colab training and GGUF export notebook
├── json_extraction_dataset_500.json  # 500-example product-to-JSON dataset
└── README.md
```

## Prerequisites

- A CUDA-capable GPU (e.g., Google Colab T4)
- Python 3.10+ with PyTorch and CUDA support

## Installation and Setup

1. Clone the repository or open `LORA_Fine_Tuning.ipynb` directly in Google Colab:
   ```bash
   git clone https://github.com/Uma-Aditya/Fine-Tuning-LLM.git
   cd Fine-Tuning-LLM
   ```

2. Install the required libraries (as run inside the notebook):
   ```bash
   pip install unsloth trl peft accelerate bitsandbytes datasets
   ```

3. Ensure `json_extraction_dataset_500.json` is present in the notebook's working directory.

## How to Run

Open `LORA_Fine_Tuning.ipynb` in Google Colab (with a GPU runtime enabled) and run the cells sequentially from top to bottom:
1. Load `json_extraction_dataset_500.json`.
2. Install dependencies and verify CUDA availability.
3. Load the 4-bit Phi-3 Mini model and attach LoRA adapters.
4. Format prompts and run `SFTTrainer` for 3 epochs.
5. Run the inference test cell and export to `gguf_model` (`q4_k_m`).

*Note: All notebook cells in the committed `.ipynb` file currently have `execution_count: null` (saved unexecuted).*

## Known Limitations

- **Training vs. Inference Prompt Mismatch:** The training dataset formats examples as `### Input: ...\n### Output: ...<|endoftext|>` from plain-text product descriptions, whereas the inference test cell formats an HTML `<div>` snippet using `tokenizer.apply_chat_template(...)`, which does not match the training prompt structure.
- **Google Colab Coupling:** The final export cell unconditionally imports `google.colab.files` to download the GGUF archive, which will raise an `ImportError` if executed outside Google Colab.
- **No Validation Split or Metrics:** The full 500-example dataset is used for training with no held-out validation split or automated JSON schema/validity evaluation.
- **Unpinned Dependencies:** No `requirements.txt` or `pyproject.toml` with pinned package versions is included.

## License

No license file is currently present in this repository.
