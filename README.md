# CSED342 HW8 — Implementing a GPT Language Model

**POSTECH | CSED342 Artificial Intelligence | Fall 2026**  
**Student:** Hyungju Ahn (20210258)  
**Instructor:** Prof. Hwanjo Yu  
**Assignment:** [assign8.pdf](assign8.pdf)

This project implements a small decoder-only Transformer language model
using PyTorch and the TinyStories dataset. It also explores architectural
modifications and training strategies to improve language modeling
performance under a five-million-parameter constraint.

## Results

### Baseline Model (Problem 2)

| Model | Validation PPL ↓ | Test PPL ↓ | Parameters |
| :--- | ---: | ---: | ---: |
| Baseline (Problem 2) | 8.2168 | 8.0718 | 4,902,400 |

### Final Improved Model (Problem 3)

| Model | Validation PPL ↓ | Parameters |
| :--- | ---: | ---: |
| Baseline | 8.2168 | 4,902,400 |
| **H6 (Final)** | **5.0972** | **4,869,112** |

The final model combines four attention heads, Pre-LN, zero dropout,
Rotary Position Embedding (RoPE), SwiGLU, and a Warmup-Stable-Decay
(WSD) learning rate schedule.

Across three random seeds, the final model achieved a **38.39% reduction
in mean validation perplexity** while using 33,288 fewer parameters
than the baseline.

- **Final report:** [final_report.pdf](report/final_report.pdf)
- **Baseline checkpoint:** [best.pt](runs/baseline/best.pt)
- **Baseline implementation:** [model.py](model.py)
- **Refined implementation:** [model_refined.py](model_refined.py)
- **Refined model configuration:** [model_refined_config.py](model_refined_config.py)
- **WSD training configuration:** [wsd.json](configs/wsd.json)
- **Final improved checkpoint (H6):** [best.pt](runs/day2-H6/best.pt)

### PPL (Perplexity)

Perplexity (PPL) is a common evaluation metric for language models, including LLMs. At each position, the model predicts a probability distribution over the next token. We use the probability of the actual next token to evaluate the prediction. A token may represent a byte or a sequence of bytes under the provided BPE tokenizer.

Let $N$ be the number of evaluated tokens and $p_i$ the probability assigned to the correct next token at position $i$, given the preceding tokens in the evaluation text.

$$
\mathcal{L}_{\mathrm{CE}}=-\frac{1}{N}\sum_{i=1}^{N}\log p_i,\qquad
\mathrm{PPL}=e^{\mathcal{L}_{\mathrm{CE}}}
$$

If every correct token receives probability 0.5, PPL is 2; if each receives 0.25, PPL is 4. **Lower PPL is better** on the same dataset and tokenizer. The evaluation script calculates PPL automatically.

## Grading

| Component | Points |
| :--- | ---: |
| Problem 1: Understanding Transformer | 30 |
| Problem 2 Part A: Model implementation | 50 |
| Problem 2 Part B: Training and evaluation | 20 |
| **Total (required)** | **100** |
| Problem 3: Further improvements (optional) | +20 |
| **Maximum including optional work** | **120** |

## 1. Setup

Clone the repository and create a Python environment.

```bash
git clone https://github.com/ahnhyungjoo02/CSED342-HW8-20210258.git
cd CSED342-HW8-20210258

conda create -n hw8 python=3.12 -y
conda activate hw8

python -m pip install -r requirements.txt
```

For the POSTECH CSE cluster, install the cluster-specific dependencies
instead.

```bash
python -m pip install -r requirements-cluster.txt
```

Request a GPU through Slurm before running GPU training commands.

### Provided model and data

The course uses a byte-level BPE tokenizer with a fixed vocabulary of **512** tokens. It was trained on the TinyStories training split only; the same tokenizer is used on the validation and test splits. A token can contain one or more bytes. The prepared data and tokenizer require no additional packages or preprocessing.

| Setting | Value |
| :--- | :--- |
| Transformer blocks | 6 |
| Embedding size | 256 |
| Attention heads | 8 |
| Context length | 128 tokens |
| Vocabulary size | 512 |
| Baseline parameters | Approximately 4.90M |
| Batch size / training steps | 16 / 5,000 |

## 2. Implement the model (Problem 2 Part A)

Complete the five TODO regions in `model.py`. The comments guide you through each task:

| TODO | Task | Points |
| :--- | :--- | ---: |
| 2a | Masked multi-head attention | 20 |
| 2b | Transformer block (Add & Norm) | 10 |
| 2c | GPT forward (embedding, blocks, final linear layer) | 10 |
| 2d | Next-token cross-entropy loss | 5 |
| 2e | Text generation | 5 |

The baseline model (Problem 2) uses Add & Norm after each attention and FeedForward sublayer, matching the lecture diagram. The model layers, splitting and joining attention heads, data batching, and training loop are provided. Follow the TODO comments. You must implement the attention calculation yourself. Do not use prebuilt attention or Transformer modules (including `nn.MultiheadAttention` and `F.scaled_dot_product_attention`). Do not load pretrained weights.

For Problem 2, edit only the TODO regions in `model.py`. For Problem 3, use `model_refined.py` and `model_refined_config.py` or add new training configurations. Leave the other provided code and settings unchanged.

```bash
python -m unittest discover -s tests -v
```

Tests may fail before all the related TODOs are implemented. Commit your implementation as you work.

## 3. Train, evaluate, and generate (Problem 2 Part B)

```bash
python train.py --out runs/baseline --device auto
python evaluate.py --checkpoint runs/baseline/best.pt --split val
python evaluate.py --checkpoint runs/baseline/best.pt --split test
python sample.py --checkpoint runs/baseline/best.pt --prompt "Once upon a time"
```

`--device auto` selects an available CUDA, or CPU device. Use `--device cuda:0` for a specific GPU. Default training uses batch size 16, 5,000 steps, and the provided model and training settings.

Training saves `best.pt`, `last.pt`, and `summary.json` in the output directory. The best checkpoint is selected using the validation loss. Evaluation saves `val_metrics.json` or `test_metrics.json` next to the checkpoint. The sample command prints generated text. Record your full-run results in the table above and include a generated example and a short discussion in your report. Use the provided settings for Problem 2. A separate experiment log is not required.

## 4. Further improvements (Problem 3 — optional, up to 20 points)

Explore ways to improve model performance. You may try different model architectures or training methods, including ideas from the lecture (e.g., activation functions, positional encoding, attention heads, learning rate, or dropout). You may focus on one idea or try several; there is no required method or minimum number of experiments. Problems 1 and 2 alone are worth 100 points.

For Problem 3, use `model_refined.py` to implement your improved model and `model_refined_config.py` to change model settings. You may reuse, modify, or replace your implementations from `model.py` and add new functions or classes. Use `GPTConfig` from `model_refined_config.py`. For training changes, use a custom training configuration (`--config`) or command-line arguments such as `--lr`.

Keep your completed Problem 2 implementation in `model.py` unchanged so that you can compare it with your improved model.

Keep the optional model within 5M parameters and use the same dataset and evaluation procedure, including the fixed BPE tokenizer with vocabulary size 512 and context length 128. If you attempt Problem 3, briefly explain each method you tried, why you chose it, and what the results show. Compare measured validation PPL and parameter counts with the baseline model (Problem 2), and cite any resources used. Optional results do not replace the required result table.

**Evaluation:** Up to 20 additional points will be awarded based on a qualitative assessment of your work, considering the improvement in validation PPL, the variety and depth of the methods attempted, the quality of implementation, and the explanation and analysis of results. A lower PPL alone does not guarantee full credit. Meaningful attempts that do not improve PPL will also be considered.

| Method / change (optional) | Validation PPL ↓ | Parameters |
| :--- | ---: | ---: |
| A · Baseline (8 heads, Post-LN, dropout 0.1) | 8.2168 | 4,902,400 |
| B · 4 heads, Post-LN, dropout 0.1 | 8.1334 | 4,902,400 |
| C · 8 heads, Pre-LN, dropout 0.1 | 6.8578 | 4,902,912 |
| D · 8 heads, Post-LN, dropout 0.0 | 7.5180 | 4,902,400 |
| E · 4 heads, Pre-LN, dropout 0.1 | 6.9045 | 4,902,912 |
| F · 4 heads, Post-LN, dropout 0.0 | 7.4220 | 4,902,400 |
| G · 8 heads, Pre-LN, dropout 0.0 | 6.1280 | 4,902,912 |
| H · 4 heads, Pre-LN, dropout 0.0 | 6.1242 | 4,902,912 |
| H1 · H + Sinusoidal Positional Encoding | 35.5546 | 4,870,144 |
| H1S · H + Scaled Sinusoidal Positional Encoding | 5.9432 | 4,870,144 |
| H1R · H + RoPE | 5.7189 | 4,870,144 |
| H2 · H + SwiGLU | 5.3890 | 4,901,880 |
| H3 · H + RoPE + SwiGLU | 5.2837 | 4,869,112 |
| **H6 · H3 + WSD Learning Rate Schedule (Final)** | **5.0972** | **4,869,112** |

All results were obtained using seed 2026 and 5,000 training steps.
Detailed experimental analysis and multi-seed evaluation are provided
in the [final report](report/final_report.pdf).

To reproduce the final improved model (H6):

```bash
HW8_EXPERIMENT=H3 python train.py \
    --module model_refined \
    --config configs/wsd.json \
    --out runs/repro-H6 \
    --seed 2026 \
    --device auto
```

To evaluate the submitted H6 checkpoint:

```bash
python evaluate.py \
    --module model_refined \
    --checkpoint runs/day2-H6/best.pt \
    --split val
```

## 5. Submit

Prepare one report covering Problems 1 and 2; a paper template is not required. The main text must not exceed 8 pages, excluding references. Add Problem 3 only if attempted.

Suggested sections: Problem 1 answers, Problem 2 implementation and test results, training/evaluation results and generated text, optional methods and results (if attempted), references if used.

Your public GitHub repository should contain your completed code, the result table and reproduction commands in this README, `report/final_report.pdf`, and your best checkpoint (`best.pt`). If you attempt Problem 3, include the corresponding code and settings. Keep the repository public throughout grading.

Keep all provided files and directories. You do not need to manually remove training outputs or cache files before committing. The provided `.gitignore` excludes unnecessary files while retaining `best.pt` in each run directory under `runs/`.

Submit **both your GitHub URL and final report PDF to PLMS** by December 26, 2026, 23:59 KST. The PDF must match the report in GitHub. Submissions up to 24 hours late receive a 50% penalty; submissions after December 27, 2026, 23:59 KST are not accepted.

Do not commit credentials or duplicate datasets.
