# QLoRA Fine-Tuning of Llama-3.2-3B-Instruct for Solid-State Physics

This mini project fine-tunes `Llama-3.2-3B-Instruct` to answer solid-state physics questions in a tutor-like style, with responses formatted in LaTeX. The training uses content from the first half of *Introduction to Solid State Physics* by Charles Kittel and is performed in two stages: (A) continued training on textbook text and (B) supervised fine-tuning on generated question–answer pairs.

## Data preparation

The source textbook was converted to LaTeX using GPT-5.2. The PDF was split into 10-page segments; each segment was uploaded manually to ChatGPT and converted into LaTeX. A follow-up prompt was then used to generate question and answer (Q \& A) pairs from the same material.

This produced:

- **Book-text dataset:** 88 chunks at a context size of 1024 tokens (equivalently 22 chunks at 4096 tokens).
- **Q&A dataset:** 1085 Q \& A pairs stored in `json` format.

## Training infrastructure

Training was performed on **Google Colab T4 GPUs**. The base model was loaded via `unsloth` with **4-bit quantization** and a maximum sequence length of **4096 tokens**. Training was implemented in **PyTorch** using the Hugging Face `SFTTrainer`.

The model was prompted to act as a **solid-state physics tutor** and to **write responses in LaTeX**. Outputs were rendered using `IPython.display` with Markdown/LaTeX formatting.

## Benchmarking setup

A fixed benchmark set of **23 solid-state physics questions** was used to compare:

1) the baseline model, and
2) the fine-tuned variants.

For generation, the maximum number of new tokens was set to **2048** with **temperature = 0.5**.

## Training process

Training started by evaluating the baseline model on the 23-question benchmark. A **PEFT/LoRA** adapter was then applied by selecting:

- LoRA rank $r$:  **8, 16, 32**
- LoRA scaling parameter $\alpha$: **16**

The optimizer learning rate was varied directly (rather than tuning $\alpha$ ).

For evaluation during training, small validation splits were used due to the limited dataset size:

- Stage A: **2%** validation split
- Stage B: **5%** validation split

The optimizer for all runs was **8-bit AdamW** with weight decay. LoRA was applied to the attention projections (query, key, value, output) and to the MLP projections (gate, up/expansion, down/reduction). A **5% LoRA dropout** and **no bias** were used.

### Stage A: Text-based continued training

Stage A fine-tuned the model on textbook text chunks at sequence lengths of **1024** and **4096** tokens. The resulting dataset sizes were: 88 samples (1024 tokens) and 22 samples (4096 tokens) with 2% validation split.

Hyperparameters explored:

- Epochs: **1, 2, 3**
- Learning rates: **1e-5, 2e-5, 5e-5, 1e-4**

Common settings:

- Warmup ratio: **3%**
- Weight decay: **0.01**
- LR scheduler: **cosine**

### Stage B: Q&A supervised fine-tuning

Stage B further fine-tuned the Stage A model on **1085** Q \& A pairs generated from the same textbook content with 5% validation split.

Hyperparameters explored:

- Epochs: **1, 2, 3**
- Learning rates: **1e-5, 2e-5, 5e-5, 1e-4**

Common settings:

- Warmup ratio: **3%**
- Weight decay: **0.01**
- LR scheduler: **cosine**

## Results and discussion

The best overall configuration used:

- LoRA rank $ r = 16 $, $\alpha = 16$
- Stage A with **4096-token** sequences, **1 epoch**, learning rate **2e-5**

This configuration improved performance over the baseline on most benchmark questions, although occasional hallucinations remained.

After Stage B fine-tuning (best observed with **1 epoch** and learning rate **1e-5**), responses became **shorter**, reflecting the style of the Q&A dataset. However, answer quality declined on several benchmark questions. This suggests that the Q&A dataset contained inaccuracies or overly terse answers, which limited the benefit of supervised fine-tuning.

## Things to improve

- **Automate data preparation** (PDF splitting, LaTeX conversion, and dataset assembly) using APIs rather than manual uploads.
- **Add expert review or filtering** for generated Q&A pairs (at minimum: remove incorrect or low-quality pairs).
- **Increase answer-length diversity** in the Q&A dataset to avoid training the model toward consistently brief responses.
- **Reduce model-to-model contamination** by mixing in human-written questions/answers or using a smaller curated set instead of relying entirely on generated data.
- **Reconsider validation strategy:** for a toy project, a validation split can be optional.

## Summary / Conclusion

This project demonstrates a QLoRA fine-tuning workflow for adapting `Llama-3.2-3B-Instruct` into a solid-state physics tutor that produces LaTeX-formatted answers. A two-stage pipeline was used: (A) continued training on textbook text from the first half of Kittel and (B) supervised fine-tuning on generated Q&A pairs. The best-performing configuration used LoRA rank $r=16$ with $\alpha=16$ and Stage A training on 4096-token sequences for 1 epoch at a learning rate of $2\times10^{-5}$. This setup improved performance over the baseline on most benchmark questions, although occasional hallucinations remained.
Stage B fine-tuning on 1085 Q&A pairs produced shorter, more style-consistent responses but reduced accuracy on the benchmark, suggesting that dataset quality and answer style strongly shaped the final model behavior. Overall, the results show that small fine-tuning can produce a physics-oriented tutor, but achieving reliable accurate responses requires careful curation of supervised Q&A data and deliberate control over response length.

> **Note:** Training data, although not the best, are omitted from this repo to avoid potential copyright infringement (source-derived content). You can regenerate the dataset from appropriately licensed or user-provided materials.
