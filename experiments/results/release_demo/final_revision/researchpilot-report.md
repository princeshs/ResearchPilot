# ResearchPilot report

Compare the architecture and training objectives of BERT and T5.

# Comparative Analysis of BERT and T5

## Introduction
BERT (Bidirectional Encoder Representations from Transformers) and T5 (Text-to-Text Transfer Transformer) are milestone models in natural language processing that leverage the Transformer architecture [1810.04805::p1::c0001, 1910.10683::p4::c0008]. However, they differ significantly in their high-level architectural designs and pre-training objectives.

## Architectural Comparison
- **BERT** is an encoder-only model designed to pre-train deep bidirectional representations by jointly conditioning on both left and right context in all layers [1810.04805::p1::c0001, 1910.10683::p11::c0032].
- **T5** uses a standard encoder-decoder Transformer structure (following Vaswani et al., 2017) and frames every language problem as a text-to-text task [1910.10683::p11::c0032, 1910.10683::p4::c0008]. Its baseline configuration consists of 12 encoder blocks and 12 decoder blocks (comparable in stack size to BERT_BASE), resulting in roughly 220 million parameters—about twice the parameter count of BERT_BASE [1910.10683::p11::c0032].

## Training Objectives
- **BERT** employs a Masked Language Model (MLM) objective alongside a Next Sentence Prediction (NSP) task [1810.04805::p2::c0004]. During MLM pre-training, 15% of tokens are chosen at random: 80% are replaced with a `[MASK]` token, 10% with a random token, and 10% left unchanged [1810.04805::p4::c0014].
- **T5** utilizes a denoising span-corruption objective. Instead of standard mask token replacements for individual tokens, consecutive spans of corrupted tokens are replaced with unique mask tokens, and the target sequence consists of the concatenated corrupted spans prefixed by their respective mask tokens [1910.10683::p22::c0066].

### Summary Table

| Feature | BERT | T5 |
| :--- | :--- | :--- |
| **Architecture Type** | Encoder-only Transformer [1810.04805::p2::c0004, 1910.10683::p11::c0032] | Encoder-decoder Transformer [1910.10683::p11::c0032] |
| **Pre-training Objectives** | Masked Language Modeling (MLM) & Next Sentence Prediction (NSP) [1810.04805::p2::c0004] | Span-corruption denoising objective [1910.10683::p22::c0066] |
| **Framework Style** | Fine-tuning representation model with output layers [1810.04805::p1::c0001] | Unified text-to-text framework for all tasks [1910.10683::p4::c0008] |
| **Parameter Scale (Base)** | ~110M parameters (single stack) [1910.10683::p11::c0032] | ~220M parameters (encoder + decoder stacks) [1910.10683::p11::c0032] |

## Claim audit

### C1 · Supported

BERT is an encoder-only model designed to pre-train deep bidirectional representations.

Both source papers explicitly note that BERT is an encoder-only model designed to pre-train deep bidirectional representations.

Evidence: 1810.04805::p1::c0001, 1910.10683::p11::c0032, 1910.10683::p21::c0063

### C2 · Supported

T5 employs a standard encoder-decoder Transformer structure and treats every problem as a text-to-text task.

The T5 paper states it uses a standard encoder-decoder Transformer and treats every problem as a text-to-text task.

Evidence: 1910.10683::p11::c0032, 1910.10683::p4::c0008

### C3 · Supported

T5's baseline model contains 12 blocks each in the encoder and decoder, yielding approximately 220 million parameters (roughly twice BERT_BASE).

The source chunk explicitly provides that the encoder and decoder each consist of 12 blocks, resulting in about 220 million parameters (roughly twice BERT_BASE).

Evidence: 1910.10683::p11::c0032

### C4 · Supported

BERT uses a Masked Language Model (MLM) and a Next Sentence Prediction (NSP) task during pre-training.

The BERT paper confirms both the Masked Language Model and Next Sentence Prediction tasks are used for pre-training.

Evidence: 1810.04805::p2::c0004

### C5 · Supported

In BERT's MLM objective, 15% of tokens are chosen randomly, with 80% replaced by [MASK], 10% by a random token, and 10% unchanged.

The exact percentages and token replacement strategies for BERT's MLM objective are directly supported by the source text.

Evidence: 1810.04805::p4::c0014

### C6 · Supported

T5 uses a denoising objective where consecutive spans of corrupted tokens are replaced with unique mask tokens and predicted by the decoder.

The T5 text describes replacing consecutive spans of corrupted tokens with unique mask tokens and predicting them as the target sequence.

Evidence: 1910.10683::p22::c0066

## Sources

- `1810.04805::p2::c0004` · BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding · p.2 · <https://arxiv.org/pdf/1810.04805#page=2>
- `1910.10683::p21::c0063` · Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer · p.21 · <https://arxiv.org/pdf/1910.10683#page=21>
- `1910.10683::p11::c0032` · Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer · p.11 · <https://arxiv.org/pdf/1910.10683#page=11>
- `1810.04805::p1::c0003` · BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding · p.1 · <https://arxiv.org/pdf/1810.04805#page=1>
- `1910.10683::p19::c0053` · Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer · p.19 · <https://arxiv.org/pdf/1910.10683#page=19>
- `1810.04805::p1::c0001` · BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding · p.1 · <https://arxiv.org/pdf/1810.04805#page=1>
- `1910.10683::p16::c0048` · Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer · p.16 · <https://arxiv.org/pdf/1910.10683#page=16>
- `1910.10683::p22::c0066` · Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer · p.22 · <https://arxiv.org/pdf/1910.10683#page=22>
- `1910.10683::p4::c0008` · Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer · p.4 · <https://arxiv.org/pdf/1910.10683#page=4>
- `1810.04805::p4::c0014` · BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding · p.4 · <https://arxiv.org/pdf/1810.04805#page=4>
- `1910.10683::p41::c0136` · Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer · p.41 · <https://arxiv.org/pdf/1910.10683#page=41>
- `1910.10683::p4::c0011` · Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer · p.4 · <https://arxiv.org/pdf/1910.10683#page=4>
- `1910.10683::p19::c0055` · Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer · p.19 · <https://arxiv.org/pdf/1910.10683#page=19>
