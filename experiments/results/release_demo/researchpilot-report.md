# ResearchPilot report

Compare the architecture and training objectives of BERT and T5.

# Comparison of BERT and T5 Architectures and Training Objectives

## Introduction
BERT (Bidirectional Encoder Representations from Transformers) and T5 (Text-to-Text Transfer Transformer) are prominent milestones in natural language processing transfer learning. While BERT popularized deep bidirectional representations using an encoder-only design [1810.04805::p1::c0001 | BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding, p.1], T5 unifies diverse NLP tasks into a single framework using a standard encoder-decoder Transformer architecture [1910.10683::p3::c0006 | Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer, p.3, 1910.10683::p11::c0032 | Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer, p.11].

## Architecture Comparison
- **BERT:** BERT is an encoder-only model consisting of a bidirectional Transformer stack [1810.04805::p13::c0055 | BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding, p.13]. It jointly conditions on both left and right context across all self-attention layers [1810.04805::p1::c0001 | BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding, p.1].
- **T5:** T5 employs a standard encoder-decoder Transformer [1910.10683::p11::c0032 | Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer, p.11]. Its baseline configuration uses 12 blocks each in the encoder and decoder with a model dimensionality of 768, scaling up to larger variants with up to 11 billion parameters [1910.10683::p37::c0114 | Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer, p.37].

## Training Objectives
- **BERT:** BERT is pre-trained using Masked Language Modeling (MLM), where random tokens are masked to fuse left and right context, and Next Sentence Prediction (NSP), which jointly pre-trains text-pair representations [1810.04805::p1::c0003 | BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding, p.1].
- **T5:** T5 frames all text processing tasks—such as translation, question answering, and classification—as text-to-text problems where the model takes text as input and generates target text [1910.10683::p3::c0006 | Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer, p.3]. Its unsupervised pre-training objective simplifies the BERT denoising objective by replacing consecutive spans of corrupted tokens with unique mask tokens and training the decoder to reconstruct the dropped spans [1910.10683::p22::c0066 | Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer, p.22].

## Summary Table
| Feature | BERT | T5 |
|---|---|---|
| Architecture | Encoder-only Transformer [1810.04805::p13::c0055 | BERT, p.13] | Encoder-decoder Transformer [1910.10683::p11::c0032 | Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer, p.11] |
| Task Framework | Fine-tuning model for classification and span prediction [1910.10683::p22::c0066 | Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer, p.22] | Unified text-to-text framework for all tasks [1910.10683::p3::c0006 | Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer, p.3] |
| Pre-training Objectives | Masked Language Model (MLM) & Next Sentence Prediction (NSP) [1810.04805::p1::c0003 | BERT, p.1] | Span-corruption denoising objective [1910.10683::p22::c0066 | Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer, p.22] |

## Claim audit

### C1 · Supported

BERT is an encoder-only model that uses bidirectional representations by jointly conditioning on left and right context in all layers.

The source chunks explicitly state that BERT is designed to pre-train deep bidirectional representations by jointly conditioning on both left and right context in all layers using an encoder-only structure.

Evidence: 1810.04805::p1::c0001, 1810.04805::p13::c0055

### C2 · Supported

BERT is pre-trained using Masked Language Modeling (MLM) and Next Sentence Prediction (NSP) objectives.

The cited evidence confirms BERT uses a masked language model (MLM) objective and a next sentence prediction task during pre-training.

Evidence: 1810.04805::p1::c0003

### C3 · Supported

T5 employs a standard encoder-decoder Transformer architecture and unifies all NLP tasks into a text-to-text framework.

The chunks explicitly verify that T5 uses a standard encoder-decoder Transformer and treats every text processing problem as a text-to-text problem.

Evidence: 1910.10683::p3::c0006, 1910.10683::p11::c0032

### C4 · Supported

T5 uses a simplified span-corruption denoising objective where consecutive corrupted spans are replaced with unique mask tokens and reconstructed by the decoder.

The text describes T5's pre-training baseline objective where consecutive spans of corrupted tokens are replaced with unique mask tokens and the decoder reconstructs the dropped spans.

Evidence: 1910.10683::p22::c0066

## Sources

- `1810.04805::p2::c0004` · BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding · p.2 · <https://arxiv.org/pdf/1810.04805#page=2>
- `1910.10683::p1::c0000` · Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer · p.1 · <https://arxiv.org/pdf/1910.10683#page=1>
- `1910.10683::p3::c0006` · Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer · p.3 · <https://arxiv.org/pdf/1910.10683#page=3>
- `1810.04805::p8::c0033` · BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding · p.8 · <https://arxiv.org/pdf/1810.04805#page=8>
- `1810.04805::p1::c0003` · BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding · p.1 · <https://arxiv.org/pdf/1810.04805#page=1>
- `1810.04805::p13::c0055` · BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding · p.13 · <https://arxiv.org/pdf/1810.04805#page=13>
- `1810.04805::p1::c0001` · BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding · p.1 · <https://arxiv.org/pdf/1810.04805#page=1>
- `1910.10683::p2::c0005` · Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer · p.2 · <https://arxiv.org/pdf/1910.10683#page=2>
- `1910.10683::p37::c0114` · Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer · p.37 · <https://arxiv.org/pdf/1910.10683#page=37>
- `1910.10683::p22::c0066` · Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer · p.22 · <https://arxiv.org/pdf/1910.10683#page=22>
- `1810.04805::p5::c0017` · BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding · p.5 · <https://arxiv.org/pdf/1810.04805#page=5>
- `1910.10683::p11::c0032` · Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer · p.11 · <https://arxiv.org/pdf/1910.10683#page=11>
- `1910.10683::p18::c0051` · Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer · p.18 · <https://arxiv.org/pdf/1910.10683#page=18>
- `1810.04805::p14::c0060` · BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding · p.14 · <https://arxiv.org/pdf/1810.04805#page=14>
- `1910.10683::p16::c0048` · Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer · p.16 · <https://arxiv.org/pdf/1910.10683#page=16>
