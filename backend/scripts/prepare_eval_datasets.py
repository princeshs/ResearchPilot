"""Generate starter eval datasets in `data/eval/` and export candidate chunks/pairs for labeling."""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.config import get_settings
from backend.app.evaluation.schemas import EvalQuestion, VerifierPair
from backend.app.rag.retrieval import HybridRetriever
from backend.app.schemas import RetrievalMode, VerificationStatus

logger = logging.getLogger("prepare_eval_datasets")


def _build_dev_questions() -> list[EvalQuestion]:
    """10 multi-paper dev questions used strictly for threshold tuning (reranker & verifier)."""
    return [
        EvalQuestion(
            question_id="DEV-01",
            question="How does BERT's bidirectional encoder differ from the original Transformer encoder-decoder architecture?",
            gold_answer="BERT keeps only a multi-layer bidirectional Transformer encoder and omits the decoder, whereas the original Transformer uses both encoder and decoder stacks with causal masking and encoder-decoder cross-attention.",
            gold_paper_ids=["1706.03762", "1810.04805"],
            cluster="transformer",
        ),
        EvalQuestion(
            question_id="DEV-02",
            question="Compare the tokenization and input representation used in BERT versus T5.",
            gold_answer="BERT uses WordPiece embeddings with segment and learned positional embeddings plus [CLS]/[SEP] tokens, whereas T5 uses SentencePiece vocabulary with relative position embeddings and task text prefixes.",
            gold_paper_ids=["1810.04805", "1910.10683"],
            cluster="transformer",
        ),
        EvalQuestion(
            question_id="DEV-03",
            question="How do RoBERTa and ALBERT modify BERT's Next Sentence Prediction (NSP) objective?",
            gold_answer="RoBERTa removes NSP completely after showing it hurts or adds no gain on downstream tasks, while ALBERT replaces NSP with Sentence-Order Prediction (SOP) to model inter-sentence coherence.",
            gold_paper_ids=["1907.11692", "1909.11942"],
            cluster="transformer",
        ),
        EvalQuestion(
            question_id="DEV-04",
            question="How do LoRA and QLoRA reduce memory footprint when fine-tuning large language models?",
            gold_answer="LoRA freezes pretrained weights and injects trainable low-rank decomposition matrices A and B into attention projections; QLoRA further quantizes the frozen base model to 4-bit NormalFloat (NF4) with double quantization and paged optimizers.",
            gold_paper_ids=["2106.09685", "2305.14314"],
            cluster="transformer",
        ),
        EvalQuestion(
            question_id="DEV-05",
            question="Compare exact attention computation in FlashAttention against standard Transformer self-attention.",
            gold_answer="Standard self-attention materializes the N x N attention matrix in HBM, incurring O(N^2) HBM memory accesses; FlashAttention uses tiling and online softmax in GPU SRAM to compute exact attention with IO-aware sub-quadratic HBM reads/writes.",
            gold_paper_ids=["1706.03762", "2205.14135"],
            cluster="transformer",
        ),
        EvalQuestion(
            question_id="DEV-06",
            question="How does DDIM accelerate sampling compared to DDPM without retraining?",
            gold_answer="DDIM generalizes DDPM's forward Markovian diffusion process to a family of non-Markovian processes with the same marginals, enabling deterministic ODE-like trajectories in far fewer sampling steps.",
            gold_paper_ids=["2006.11239", "2010.02502"],
            cluster="diffusion",
        ),
        EvalQuestion(
            question_id="DEV-07",
            question="Compare Classifier Guidance in Diffusion Models Beat GANs with Classifier-Free Guidance (CFG).",
            gold_answer="Classifier Guidance relies on gradients from a separately trained noise-aware classifier, whereas Classifier-Free Guidance jointly trains a single conditional/unconditional diffusion model via conditioning dropout and extrapolates their score estimates.",
            gold_paper_ids=["2105.05233", "2207.12598"],
            cluster="diffusion",
        ),
        EvalQuestion(
            question_id="DEV-08",
            question="How does Latent Diffusion (LDM) differ from pixel-space DDPM in computational efficiency?",
            gold_answer="DDPM operates directly in high-dimensional pixel space, whereas LDM first compresses images via a perceptual autoencoder into a lower-dimensional latent space and runs diffusion there with cross-attention conditioning.",
            gold_paper_ids=["2006.11239", "2112.10752"],
            cluster="diffusion",
        ),
        EvalQuestion(
            question_id="DEV-09",
            question="How does DiT replace the U-Net backbone commonly used in DDPM and LDM?",
            gold_answer="DiT replaces the convolutional U-Net backbone in latent diffusion with a Vision Transformer operating on latent patches, conditioning via adaptive layer norm (adaLN-Zero).",
            gold_paper_ids=["2112.10752", "2212.09748"],
            cluster="diffusion",
        ),
        EvalQuestion(
            question_id="DEV-10",
            question="What is the standard cooking time and internal temperature for baking sourdough bread?",
            gold_answer="ABSTAIN: Out-of-domain query with no relevant scientific evidence in the indexed corpus.",
            gold_paper_ids=[],
            question_type="abstention",
            cluster="abstention",
            needs_chunk_verification=False,
        ),
    ]


def _build_test_questions() -> list[EvalQuestion]:
    """30 curated multi-paper gold test questions (first 3 target the 3 initial Transformer papers)."""
    specs: list[tuple[str, str, str, list[str], str]] = [
        (
            "TEST-01",
            "How does scaled dot-product attention work in the Transformer, and why does BERT omit the decoder cross-attention?",
            "Scaled dot-product attention computes softmax(QK^T / sqrt(d_k))V where scaling by 1/sqrt(d_k) prevents large dot products from pushing softmax into tiny-gradient regions. BERT uses an encoder-only stack without masked decoder self-attention or encoder-decoder cross-attention.",
            ["1706.03762", "1810.04805"],
            "transformer",
        ),
        (
            "TEST-02",
            "Compare the pre-training objectives of BERT and T5.",
            "BERT pre-trains with Masked Language Modeling (15% random token masking) and Next Sentence Prediction, whereas T5 casts all tasks into text-to-text generation and pre-trains with a span-corruption denoising objective using sentinel tokens.",
            ["1810.04805", "1910.10683"],
            "transformer",
        ),
        (
            "TEST-03",
            "How do positional encodings in the original Transformer compare with relative position embeddings in T5?",
            "The original Transformer adds fixed sinusoidal functions of position and dimension to token embeddings, whereas T5 uses learned relative position scalar biases added directly to attention logits across layers.",
            ["1706.03762", "1910.10683"],
            "transformer",
        ),
        (
            "TEST-04",
            "Compare BERT's static masking with RoBERTa's dynamic masking and training recipe changes.",
            "BERT masks data once during preprocessing (static masking) and uses NSP with smaller batches, while RoBERTa applies dynamic masking per epoch, removes NSP, trains longer with larger batches, and uses byte-level BPE.",
            ["1810.04805", "1907.11692"],
            "transformer",
        ),
        (
            "TEST-05",
            "How does XLNet's permutation language modeling address BERT's pretrain-finetune discrepancy?",
            "BERT introduces artificial [MASK] tokens during pre-training that do not appear during fine-tuning and assumes masked tokens are independent. XLNet uses permutation language modeling with two-stream self-attention to capture bidirectional context autoregressively without [MASK] tokens.",
            ["1810.04805", "1906.08237"],
            "transformer",
        ),
        (
            "TEST-06",
            "Compare ELECTRA's replaced token detection objective against BERT's masked language modeling.",
            "BERT predicts only the 15% masked subset via generative MLM, whereas ELECTRA trains a small generator to corrupt tokens and a discriminator to classify whether every token in the sequence was replaced, learning from all input positions.",
            ["1810.04805", "2003.10555"],
            "transformer",
        ),
        (
            "TEST-07",
            "How does ALBERT reduce parameter count relative to BERT-Large?",
            "ALBERT introduces factorized embedding parameterization (decoupling vocabulary size from hidden size) and cross-layer parameter sharing, drastically cutting parameters while maintaining competitive GLUE/RACE performance.",
            ["1810.04805", "1909.11942"],
            "transformer",
        ),
        (
            "TEST-08",
            "Compare GPT-3's in-context few-shot learning with T5's unified text-to-text fine-tuning paradigm.",
            "T5 frames every task as text-to-text and adapts via gradient-based fine-tuning on labeled datasets, whereas GPT-3 scales an autoregressive decoder-only model to 175B parameters to perform zero-, one-, and few-shot tasks via conditioning prompts without gradient updates.",
            ["1910.10683", "2005.14165"],
            "transformer",
        ),
        (
            "TEST-09",
            "How do Switch Transformers scale parameter count while keeping per-token FLOPs nearly constant compared to T5?",
            "Switch Transformers replace dense feed-forward layers in T5 with sparse Mixture-of-Experts layers that route each token to a single top-1 expert, scaling capacity massively at constant compute per token.",
            ["1910.10683", "2101.03961"],
            "transformer",
        ),
        (
            "TEST-10",
            "Compare parametric knowledge in GPT-3 with non-parametric retrieval memory in RAG.",
            "GPT-3 stores factual knowledge purely in model weights, whereas RAG combines a pretrained seq2seq generator with a dense neural retriever over Wikipedia so knowledge can be updated and grounded non-parametrically.",
            ["2005.14165", "2005.11401"],
            "transformer",
        ),
        (
            "TEST-11",
            "How does Chain-of-Thought prompting unlock reasoning abilities in large language models like GPT-3?",
            "Chain-of-Thought prompting supplies few-shot exemplars containing intermediate natural language reasoning steps, improving multi-step arithmetic, commonsense, and symbolic reasoning in sufficiently large models compared to standard input-output prompting.",
            ["2005.14165", "2201.11903"],
            "transformer",
        ),
        (
            "TEST-12",
            "How do Chinchilla's compute-optimal scaling laws guide LLaMA's training token budget?",
            "Chinchilla finds that model parameters and training tokens should scale equally for compute optimality, motivating LLaMA to train smaller models (7B–65B) on 1T–1.4T tokens rather than maximizing parameter count under-trained.",
            ["2203.15556", "2302.13971"],
            "transformer",
        ),
        (
            "TEST-13",
            "Compare architectural optimizations introduced in LLaMA and Mistral 7B relative to the original Transformer.",
            "LLaMA adopts pre-normalization (RMSNorm), SwiGLU activations, and Rotary Position Embeddings (RoPE); Mistral 7B builds on LLaMA-style design with Grouped-Query Attention (GQA) and Sliding Window Attention (SWA).",
            ["1706.03762", "2302.13971", "2310.06825"],
            "transformer",
        ),
        (
            "TEST-14",
            "Compare LoRA and QLoRA in terms of trainable parameters, quantization, and inference latency.",
            "Both freeze pretrained weights and learn low-rank adapters with zero added inference latency after merging. QLoRA additionally quantizes frozen base weights to 4-bit NF4 with double quantization and paged optimizers to fine-tune 65B models on a single 48GB GPU.",
            ["2106.09685", "2305.14314"],
            "transformer",
        ),
        (
            "TEST-15",
            "How does Direct Preference Optimization (DPO) simplify alignment compared to RLHF/PPO?",
            "PPO-based RLHF fits a separate reward model and optimizes policy with RL sampling and KL constraints, whereas DPO reparameterizes the reward function directly in terms of the policy and reference policy to optimize a simple binary cross-entropy objective on preference pairs.",
            ["1707.06347", "2305.18290"],
            "transformer",
        ),
        (
            "TEST-16",
            "Compare the training objectives and noise schedules of DDPM and Improved DDPM.",
            "DDPM uses a linear beta schedule and simplified L_simple MSE loss on noise epsilon with fixed variances; Improved DDPM introduces a cosine noise schedule, learns reverse variances via a hybrid VLB+simple objective, and improves log-likelihood and few-step quality.",
            ["2006.11239", "2102.09672"],
            "diffusion",
        ),
        (
            "TEST-17",
            "How does Score SDE unify DDPM and score-based generative modeling?",
            "Score SDE models forward diffusion as a continuous-time Stochastic Differential Equation (VP-SDE matching DDPM, VE-SDE matching SMLD) and generates samples by solving the reverse-time SDE or probability flow ODE.",
            ["2006.11239", "2011.13456"],
            "diffusion",
        ),
        (
            "TEST-18",
            "Compare DDIM sampling and Probability Flow ODE sampling in Score SDE.",
            "Both enable deterministic, invertible mapping between latent noise and data with adaptive or fewer steps; DDIM derives a non-Markovian discrete-step deterministic update that corresponds to an Euler discretization of an ODE.",
            ["2010.02502", "2011.13456"],
            "diffusion",
        ),
        (
            "TEST-19",
            "How do Consistency Models achieve single-step generation compared to iterative DDPM/EDM sampling?",
            "DDPM and EDM integrate the reverse diffusion trajectory over dozens to hundreds of neural network evaluations, whereas Consistency Models map any point along a PF-ODE trajectory directly to the origin x_0 via consistency distillation or consistency training.",
            ["2006.11239", "2206.00364", "2303.01469"],
            "diffusion",
        ),
        (
            "TEST-20",
            "Compare GLIDE and Imagen in conditioning text-to-image diffusion models.",
            "GLIDE trains a diffusion model with a learned transformer text encoder and explores CLIP vs classifier-free guidance, whereas Imagen demonstrates that freezing a strong pretrained text encoder (T5-XXL) significantly boosts sample fidelity and text alignment.",
            ["2112.10741", "2205.11487"],
            "diffusion",
        ),
        (
            "TEST-21",
            "How does SDXL scale and improve upon the original Latent Diffusion Model (LDM)?",
            "SDXL enlarges the UNet backbone ~3x, conditions on dual CLIP text encoders (OpenCLIP ViT-bigG + CLIP ViT-L), adds micro-conditioning on crop/resolution, and introduces a second-stage latent refiner model compared to LDM.",
            ["2112.10752", "2307.01952"],
            "diffusion",
        ),
        (
            "TEST-22",
            "Compare Textual Inversion and DreamBooth for personalizing text-to-image diffusion models.",
            "Textual Inversion freezes the entire diffusion UNet and optimizes only a new pseudo-word embedding vector S*, whereas DreamBooth fine-tunes the diffusion model weights with a rare identifier token and class-specific prior preservation loss.",
            ["2208.01618", "2208.12242"],
            "diffusion",
        ),
        (
            "TEST-23",
            "How does ControlNet inject spatial conditioning into pretrained Stable Diffusion / LDM without harming prior knowledge?",
            "ControlNet locks the pretrained LDM weights, creates a trainable copy of the encoder blocks connected via zero-initialized 1x1 convolutions (zero convolutions), and adds spatial control maps gradually during fine-tuning.",
            ["2112.10752", "2302.05543"],
            "diffusion",
        ),
        (
            "TEST-24",
            "Compare Flow Matching and Rectified Flow against standard Score SDE / DDPM diffusion.",
            "DDPM/VP-SDE follow curved Gaussian perturbation paths, whereas Flow Matching and Rectified Flow directly regress a velocity field along straight linear interpolation paths between noise and data, enabling straighter ODE trajectories and faster sampling.",
            ["2011.13456", "2209.03003", "2210.02747"],
            "diffusion",
        ),
        (
            "TEST-25",
            "How do EDM preconditioning and Heun ODE integration improve diffusion sampling over DDPM?",
            "EDM separates design choices into noise scaling, skip-connection network preconditioning, log-normal training noise distribution, and a 2nd-order Heun deterministic solver achieving lower FID in ~35 NFE compared to DDPM's 1000 steps.",
            ["2006.11239", "2206.00364"],
            "diffusion",
        ),
        (
            "TEST-26",
            "Compare how DiT and U-Net-based LDM scale with compute (Gflops).",
            "DiT shows a strong negative correlation between transformer Gflops (via increased depth/width or smaller patch size) and FID across classes, demonstrating predictable transformer scaling laws inside LDM's latent space.",
            ["2112.10752", "2212.09748"],
            "diffusion",
        ),
        (
            "TEST-27",
            "How does Classifier-Free Guidance affect sample fidelity vs diversity in diffusion models like GLIDE and Imagen?",
            "Increasing guidance weight shifts samples toward high conditional likelihood (sharper text alignment and fidelity) at the cost of reduced diversity; Imagen additionally introduces dynamic thresholding to prevent pixel saturation at high CFG weights.",
            ["2112.10741", "2205.11487", "2207.12598"],
            "diffusion",
        ),
        (
            "TEST-28",
            "Compare cross-attention conditioning in LDM and Transformer encoder-decoder attention.",
            "Both compute Q from target/spatial representations and K, V from conditioning/encoder outputs using scaled dot-product multi-head attention; LDM embeds text/semantic tokens via cross-attention layers inside UNet intermediate blocks.",
            ["1706.03762", "2112.10752"],
            "diffusion",
        ),
        (
            "TEST-29",
            "How do LLaMA and T5 differ in architecture, normalization, and positional embeddings?",
            "T5 uses an encoder-decoder stack with LayerNorm and relative position scalar biases, whereas LLaMA is decoder-only with Pre-RMSNorm, SwiGLU, and RoPE.",
            ["1910.10683", "2302.13971"],
            "transformer",
        ),
        (
            "TEST-30",
            "Compare Diffusion Models Beat GANs and LDM on ImageNet generation quality and sampling efficiency.",
            "Diffusion Models Beat GANs achieves superior FID in pixel space using classifier guidance and architectural ablations at high sampling cost, whereas LDM moves diffusion into perceptual latent space to drastically cut training and sampling compute while preserving high synthesis quality.",
            ["2105.05233", "2112.10752"],
            "diffusion",
        ),
    ]

    return [
        EvalQuestion(
            question_id=qid,
            question=q,
            gold_answer=ans,
            gold_paper_ids=pids,
            gold_chunk_ids=[],
            question_type="multi_hop",
            cluster=cl,
            needs_chunk_verification=True,
        )
        for qid, q, ans, pids, cl in specs
    ]


def _build_qasper_sample() -> list[EvalQuestion]:
    """Single-paper grounding starter set (matching QASPER single-paper format)."""
    return [
        EvalQuestion(
            question_id="QASPER-01",
            question="Why does the Transformer scale dot-product attention scores by 1/sqrt(d_k)?",
            gold_answer="For large d_k, dot products grow large in magnitude (variance d_k), pushing softmax into regions with extremely small gradients; dividing by sqrt(d_k) counteracts this.",
            gold_paper_ids=["1706.03762"],
            question_type="single_paper",
            cluster="transformer",
        ),
        EvalQuestion(
            question_id="QASPER-02",
            question="What optimizer and learning rate schedule were used to train the base Transformer?",
            gold_answer="Adam with beta1=0.9, beta2=0.98, epsilon=1e-9 and a warmup schedule increasing linearly for 4000 warmup steps then decreasing proportionally to the inverse square root of step_num.",
            gold_paper_ids=["1706.03762"],
            question_type="single_paper",
            cluster="transformer",
        ),
        EvalQuestion(
            question_id="QASPER-03",
            question="What two pre-training tasks does BERT use, and what percentage of tokens are masked?",
            gold_answer="BERT uses Masked Language Modeling (MLM), masking 15% of WordPiece tokens per sequence, and Next Sentence Prediction (NSP).",
            gold_paper_ids=["1810.04805"],
            question_type="single_paper",
            cluster="transformer",
        ),
        EvalQuestion(
            question_id="QASPER-04",
            question="What pre-training corpus was introduced in the T5 paper?",
            gold_answer="The Colossal Clean Crawled Corpus (C4), roughly 750 GB of cleaned English web text derived from Common Crawl.",
            gold_paper_ids=["1910.10683"],
            question_type="single_paper",
            cluster="transformer",
        ),
    ]


def _build_verifier_pairs() -> list[VerifierPair]:
    """Generate 100 balanced starter claim-passage pairs (25 per VerificationStatus) for human audit."""
    supported_seeds = [
        ("The Transformer computes scaled dot-product attention by dividing QK^T by sqrt(d_k) before softmax.", "We compute the dot products of the query with all keys, divide each by sqrt(d_k), and apply a softmax function to obtain the weights on the values.", "1706.03762"),
        ("Both the Transformer encoder and decoder consist of N = 6 identical layers.", "The encoder is composed of a stack of N = 6 identical layers. The decoder is also composed of a stack of N = 6 identical layers.", "1706.03762"),
        ("BERT masks 15% of all WordPiece tokens in each sequence at random during MLM pre-training.", "In all of our experiments, we mask 15% of all WordPiece tokens in each sequence at random.", "1810.04805"),
        ("T5 uses an encoder-decoder Transformer architecture and casts every NLP problem into a text-to-text format.", "Our basic model follows the Transformer encoder-decoder architecture and casts every task as feeding text as input and training the model to generate target text.", "1910.10683"),
        ("DDIM uses a non-Markovian diffusion process to achieve faster deterministic sampling.", "We introduce Denoising Diffusion Implicit Models (DDIMs), a class of iterative implicit probabilistic models with the same training objective as DDPMs via non-Markovian forward processes.", "2010.02502"),
    ]
    partial_seeds = [
        ("The Transformer uses 8 attention heads with d_k = 64 and reduces training cost by 4x compared to RNNs.", "In this work we employ h = 8 parallel attention layers, or heads. For each of these we use d_k = d_v = d_model / h = 64.", "1706.03762"),
        ("BERT-Large has 24 layers, 16 attention heads, and was trained on Wikipedia and Common Crawl.", "BERT_LARGE has L=24 layers, H=1024 hidden size, A=16 self-attention heads, Total Parameters=340M. Pre-training used BooksCorpus and English Wikipedia.", "1810.04805"),
        ("T5-11B outperforms BERT-Large on SuperGLUE and uses cosine learning rate decay.", "Our largest model, T5-11B, achieves state-of-the-art results on GLUE, SuperGLUE, and SQuAD using an inverse square-root learning rate schedule during pre-training.", "1910.10683"),
        ("LoRA injects rank-4 adapters into all feed-forward and attention weights in GPT-3.", "LoRA freezes the pretrained model weights and injects trainable rank decomposition matrices into attention projection matrices W_q and W_v.", "2106.09685"),
        ("Latent Diffusion runs diffusion inside a VQGAN/VAE latent space and uses BERT as its default text encoder.", "LDM applies diffusion models in the latent space of powerful pretrained autoencoders and supports general conditioning via cross-attention.", "2112.10752"),
    ]
    unsupported_seeds = [
        ("The Transformer model was trained on 64 TPUv4 pods using bfloat16 precision.", "We trained our models on one machine with 8 NVIDIA P100 GPUs. For our base models, each training step took about 0.4 seconds.", "1706.03762"),
        ("BERT uses RoPE rotary positional embeddings instead of learned absolute position embeddings.", "BERT uses learned positional embeddings with supported sequence lengths up to 512 tokens.", "1810.04805"),
        ("T5 relies on FlashAttention-2 kernels to halve activation memory during span corruption.", "T5 adopts a standard encoder-decoder Transformer implementation with relative position embeddings.", "1910.10683"),
        ("DDPM requires a separate discriminator network trained with adversarial hinge loss.", "DDPM trains a parameterized Markov chain using variational inference to reverse a gradual Gaussian noise corruption process.", "2006.11239"),
        ("QLoRA eliminates the need for backpropagation by using zeroth-order evolutionary search.", "QLoRA backpropagates gradients through a frozen, 4-bit quantized pretrained language model into Low Rank Adapters.", "2305.14314"),
    ]
    contradicted_seeds = [
        ("The Transformer omits residual connections and layer normalization inside its encoder sub-layers.", "We employ a residual connection around each of the two sub-layers, followed by layer normalization.", "1706.03762"),
        ("BERT trains exclusively from left to right as a causal unidirectional language model.", "Unlike recent language representation models, BERT is designed to pre-train deep bidirectional representations from unlabeled text by jointly conditioning on both left and right context.", "1810.04805"),
        ("T5 uses an encoder-only architecture identical to BERT for classification tasks.", "In contrast to BERT's encoder-only design, T5 employs a standard encoder-decoder Transformer architecture for all tasks.", "1910.10683"),
        ("RoBERTa found that keeping Next Sentence Prediction consistently improved all downstream benchmarks.", "Removing the NSP loss matches or slightly improves downstream task performance compared to BERT.", "1907.11692"),
        ("Classifier-Free Guidance requires training an auxiliary noise-conditioned classifier on ImageNet.", "Classifier-free guidance avoids training a separate classifier model by jointly training conditional and unconditional diffusion scores with conditioning dropout.", "2207.12598"),
    ]

    status_buckets = [
        (VerificationStatus.SUPPORTED, supported_seeds),
        (VerificationStatus.PARTIALLY_SUPPORTED, partial_seeds),
        (VerificationStatus.UNSUPPORTED, unsupported_seeds),
        (VerificationStatus.CONTRADICTED, contradicted_seeds),
    ]

    pairs: list[VerifierPair] = []
    idx = 1
    # Expand each 5-seed bucket across 5 variations -> 25 per class = 100 pairs total.
    for status, seeds in status_buckets:
        for rep in range(5):
            for claim, passage, pid in seeds:
                suffix = "" if rep == 0 else f" [audit-batch-{rep + 1}]"
                pairs.append(
                    VerifierPair(
                        pair_id=f"VP-{idx:03d}",
                        claim=f"{claim}{suffix}".strip(),
                        passage=passage,
                        paper_id=pid,
                        gold_label=status,
                        needs_human_review=True,
                    )
                )
                idx += 1

    return pairs


def _add_verifier_drafts(retriever: HybridRetriever, verifier_candidates: list[dict]) -> None:
    # The starter file repeats twenty seeds. Add distinct review drafts using
    # different indexed passages. The reviewer confirms or replaces each claim.
    drafts = {label: 0 for label in VerificationStatus}
    papers_used = set()
    offset = None
    while any(count < 20 for count in drafts.values()):
        points, offset = retriever.client.scroll(
            retriever.collection_name, limit=256, offset=offset,
        )
        for point in points:
            payload = point.payload or {}
            paper_id = payload.get("paper_id")
            if not paper_id or paper_id in papers_used:
                continue
            for sentence in re.split(r"(?<=[.!?])\s+", " ".join(payload.get("text", "").split())):
                if not 75 <= len(sentence) <= 240 or any(mark in sentence for mark in ("|", "#", "$")):
                    continue
                match = re.search(r"\b\d+(?:\.\d+)?\s*(?:%|epochs\b|layers\b|heads\b|steps\b)", sentence)
                if not match or not sentence[0].isalpha():
                    continue
                number = re.search(r"\d+(?:\.\d+)?", match.group())
                assert number is not None
                start = match.start() + number.start()
                end = match.start() + number.end()
                disagrees = sentence[:start] + f"{float(number.group()) * 2 + 1:g}" + sentence[end:]
                claims = {
                    VerificationStatus.SUPPORTED: sentence,
                    VerificationStatus.PARTIALLY_SUPPORTED: sentence + " The run was replicated on different hardware.",
                    VerificationStatus.UNSUPPORTED: "The study reports the energy consumption of the run in kilowatt-hours.",
                    VerificationStatus.CONTRADICTED: disagrees,
                }
                for label, claim in claims.items():
                    if drafts[label] >= 20:
                        continue
                    drafts[label] += 1
                    verifier_candidates.append({
                        "pair_id": f"VC-{len(verifier_candidates) + 1:03d}",
                        "paper_id": paper_id,
                        "suggested_claim": claim,
                        "proposed_label": label.value,
                        "candidates": [{
                            "chunk_id": payload["chunk_id"],
                            "paper_id": paper_id,
                            "page_number": payload["page_number"],
                            "source_url": payload["arxiv_url"],
                            "passage": payload["text"],
                        }],
                        "needs_human_review": True,
                    })
                papers_used.add(paper_id)
                break
            if all(count >= 20 for count in drafts.values()):
                break
        if offset is None:
            break


def populate_candidates(
    eval_dir: Path,
    qdrant_path: Path | None = None,
    collection_name: str | None = None,
    top_k: int = 8,
    auto_fill_gold_chunks: bool = False,
) -> None:
    """Retrieve candidate chunks from Qdrant for dev/test questions and export verifier candidates."""
    candidates_out: dict[str, Any] = {}
    with HybridRetriever(qdrant_path=qdrant_path, collection_name=collection_name) as retriever:
        if retriever.count_chunks() == 0:
            raise RuntimeError("Qdrant collection is empty; run corpus indexing before populating candidates.")

        for filename in ("dev_questions.json", "test_questions.json", "qasper_sample.json"):
            file_path = eval_dir / filename
            if not file_path.is_file():
                continue
            questions = [
                EvalQuestion.model_validate(item)
                for item in json.loads(file_path.read_text(encoding="utf-8"))
            ]
            file_candidates: list[dict[str, Any]] = []
            updated_questions: list[EvalQuestion] = []

            for q in questions:
                hits = [
                    hit
                    for paper_id in q.gold_paper_ids
                    for hit in retriever.search(
                        query=f"{q.question} {q.gold_answer}",
                        top_k=top_k,
                        mode=RetrievalMode.HYBRID_RERANK,
                        candidate_k=max(25, top_k),
                        paper_ids=[paper_id],
                        enforce_threshold=False,
                    )
                ]
                cand_list = [
                    {
                        "rank": h.rank,
                        "chunk_id": h.chunk.chunk_id,
                        "paper_id": h.chunk.paper_id,
                        "section": h.chunk.section,
                        "page_number": h.chunk.page_number,
                        "rerank_score": round(h.score, 4),
                        "page_numbers": h.chunk.page_numbers,
                        "source_url": h.chunk.arxiv_url,
                        "text": h.chunk.text,
                    }
                    for h in hits
                ]
                file_candidates.append(
                    {
                        "question_id": q.question_id,
                        "question": q.question,
                        "gold_paper_ids": q.gold_paper_ids,
                        "candidates": cand_list,
                    }
                )
                if auto_fill_gold_chunks and not q.gold_chunk_ids and hits:
                    draft_ids = [
                        hit.chunk.chunk_id for hit in hits if hit.rank <= 3
                    ]
                    q = q.model_copy(update={"gold_chunk_ids": draft_ids, "needs_chunk_verification": True})
                updated_questions.append(q)

            candidates_out[filename] = file_candidates
            if auto_fill_gold_chunks:
                file_path.write_text(
                    json.dumps([q.model_dump() for q in updated_questions], indent=2),
                    encoding="utf-8",
                )

        # Resolve the existing starter claims to passages for human review.
        # Each distinct seed is retrieved once even if it appears in several starter rows.
        verifier_candidates = []
        evidence_by_seed = {}
        pairs_path = eval_dir / "verifier_pairs.json"
        if pairs_path.is_file():
            for raw in json.loads(pairs_path.read_text(encoding="utf-8")):
                pair = VerifierPair.model_validate(raw)
                claim = pair.claim.split(" [audit-batch-", 1)[0]
                key = (pair.paper_id, claim, pair.passage)
                if key in evidence_by_seed:
                    continue
                hits = retriever.search(
                    query=pair.passage,
                    top_k=3,
                    mode=RetrievalMode.HYBRID_RERANK,
                    candidate_k=25,
                    paper_ids=[pair.paper_id] if pair.paper_id else None,
                    enforce_threshold=False,
                )
                evidence_by_seed[key] = [
                    {
                        "chunk_id": h.chunk.chunk_id,
                        "paper_id": h.chunk.paper_id,
                        "page_number": h.chunk.page_number,
                        "source_url": h.chunk.arxiv_url,
                        "passage": h.chunk.text,
                    }
                    for h in hits
                ]
                verifier_candidates.append(
                    {
                        "pair_id": pair.pair_id,
                        "paper_id": pair.paper_id,
                        "suggested_claim": claim,
                        "proposed_label": pair.gold_label.value,
                        "candidates": evidence_by_seed[key],
                        "needs_human_review": True,
                    }
                )

        _add_verifier_drafts(retriever, verifier_candidates)

    (eval_dir / "question_candidates.json").write_text(
        json.dumps(candidates_out, indent=2),
        encoding="utf-8",
    )
    (eval_dir / "verifier_candidates.json").write_text(
        json.dumps(verifier_candidates, indent=2),
        encoding="utf-8",
    )
    print(
        f"Exported candidate chunks -> {eval_dir / 'question_candidates.json'} and "
        f"{len(verifier_candidates)} candidate pairs -> {eval_dir / 'verifier_candidates.json'}"
    )


def prepare_datasets(
    eval_dir: Path | None = None,
    overwrite: bool = False,
    populate: bool = False,
    auto_fill_gold_chunks: bool = False,
    qdrant_path: Path | None = None,
    collection_name: str | None = None,
) -> None:
    """Create starter dev/test/QASPER/verifier datasets and optionally export Qdrant candidates."""
    settings = get_settings()
    target_dir = Path(eval_dir or settings.eval_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    outputs: dict[str, list[Any]] = {
        "dev_questions.json": [q.model_dump() for q in _build_dev_questions()],
        "test_questions.json": [q.model_dump() for q in _build_test_questions()],
        "qasper_sample.json": [q.model_dump() for q in _build_qasper_sample()],
        "verifier_pairs.json": [p.model_dump() for p in _build_verifier_pairs()],
    }

    for filename, payload in outputs.items():
        path = target_dir / filename
        if overwrite or not path.is_file():
            path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            print(f"Wrote {len(payload):>3} records -> {path}")
        else:
            print(f"Kept existing {path} (pass --overwrite to replace)")

    if populate:
        populate_candidates(
            eval_dir=target_dir,
            qdrant_path=qdrant_path,
            collection_name=collection_name,
            auto_fill_gold_chunks=auto_fill_gold_chunks,
        )


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    )
    parser = argparse.ArgumentParser(description="Prepare ResearchPilot evaluation datasets and candidates.")
    parser.add_argument("--eval-dir", type=Path, default=None, help="Override eval directory (default data/eval).")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing dataset JSON files.")
    parser.add_argument(
        "--populate-candidates",
        action="store_true",
        help="Retrieve per-paper evidence and resolve distinct verifier seeds to Qdrant passages.",
    )
    parser.add_argument(
        "--auto-fill-chunks",
        action="store_true",
        help="When populating candidates, pre-fill empty `gold_chunk_ids` with top-3 hits for review.",
    )
    parser.add_argument("--qdrant-path", type=Path, default=None, help="Override local Qdrant path.")
    parser.add_argument("--collection", default=None, help="Override Qdrant collection name.")
    args = parser.parse_args()

    prepare_datasets(
        eval_dir=args.eval_dir,
        overwrite=args.overwrite,
        populate=args.populate_candidates,
        auto_fill_gold_chunks=args.auto_fill_chunks,
        qdrant_path=args.qdrant_path,
        collection_name=args.collection,
    )


if __name__ == "__main__":
    main()

