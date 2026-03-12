# Medical QA Fine-Tuning Pipeline

Fine-tuned **Microsoft Phi-3 Mini (3.8B)** for medical question answering using **QLoRA** and **Supervised Fine-Tuning (SFT)** on the ChatDoctor-HealthCareMagic-100k dataset. Achieved significant improvements over the base model across ROUGE and BERTScore metrics while training only 1.47% of total parameters on a single T4 GPU.

## Results

| Metric | Base Model | Fine-Tuned | Improvement |
|----------|-----------|-----------|-------------|
| ROUGE-1 | 0.2450 | 0.3013 | +23.0% |
| ROUGE-2 | 0.0281 | 0.0636 | +126.0% |
| ROUGE-L | 0.1200 | 0.1703 | +42.0% |
| BERTScore F1 | 0.8261 | 0.8480 | +2.7% |

## Tech Stack

- **Model**: Microsoft Phi-3 Mini 4K Instruct (3.8B parameters)
- **Fine-Tuning**: QLoRA via Unsloth + PEFT (4-bit quantization, LoRA rank 16)
- **Training Framework**: Hugging Face Transformers, TRL (SFTTrainer)
- **Dataset**: [ChatDoctor-HealthCareMagic-100k](https://huggingface.co/datasets/lavita/ChatDoctor-HealthCareMagic-100k) (112K medical Q&A pairs)
- **Evaluation**: ROUGE Score, BERTScore
- **Hardware**: Google Colab (NVIDIA Tesla T4, 16GB VRAM)

## Pipeline Overview

```
Dataset (112K medical Q&A) ──► Instruction Formatting ──► Tokenization
                                                              │
                                                              ▼
                                              QLoRA Fine-Tuning (Phi-3 Mini)
                                              • 4-bit quantization
                                              • LoRA rank 16, alpha 16
                                              • 7 target modules (QKV + MLP)
                                              • Gradient checkpointing
                                              • 2 epochs, batch size 8
                                                              │
                                                              ▼
                                              Evaluation (50 held-out samples)
                                              • ROUGE-1 / ROUGE-2 / ROUGE-L
                                              • BERTScore F1
                                              • Qualitative comparison
```

## Training Configuration

| Parameter | Value |
|-----------|-------|
| Base Model | `unsloth/phi-3-mini-4k-instruct-bnb-4bit` |
| LoRA Rank | 16 |
| LoRA Alpha | 16 |
| Target Modules | q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj |
| Trainable Parameters | 29,884,416 / 2,039,024,640 (1.47%) |
| Max Sequence Length | 2048 |
| Training Samples | 5,000 |
| Validation Samples | 500 |
| Epochs | 2 |
| Batch Size | 2 (× 4 gradient accumulation = effective 8) |
| Learning Rate | 2e-4 |
| Training Time | ~90 minutes |

## Training Loss Curve

| Step | Training Loss | Validation Loss |
|------|--------------|-----------------|
| 100 | 2.1145 | 2.0856 |
| 300 | 2.0047 | 2.0115 |
| 600 | 1.9458 | 1.9661 |
| 900 | 1.8760 | 1.9493 |
| 1200 | 1.8696 | 1.9338 |

## Prompt Format

```
### Instruction:
You are a helpful medical assistant. Answer the following medical question accurately.

### Question:
{patient_question}

### Answer:
{model_response}
```

## Getting Started

### Requirements

```
unsloth
transformers
datasets
trl
torch
rouge-score
bert-score
```

### Run

Open `sft-slm.ipynb` in Google Colab with a T4 GPU runtime and run all cells sequentially. The notebook handles installation, data loading, training, and evaluation end-to-end.

## Project Structure

```
SFT-SLM/
├── sft-slm.ipynb      # Full pipeline notebook
└── README.md
```
