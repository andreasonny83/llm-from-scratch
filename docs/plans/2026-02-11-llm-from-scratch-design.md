# LLM From Scratch - Design Document

**Date:** 2026-02-11
**Goal:** Educational implementation of a decoder-only transformer for character-level text generation
**Technology:** TypeScript/Node.js with TensorFlow.js
**Training Data:** Shakespeare corpus

## Overview

Build a tiny transformer-based language model to understand core LLM concepts, particularly the attention mechanism. The model will be small enough to train on CPU in a few hours while still demonstrating real learning.

## Architecture

**Model Type:** Decoder-only transformer (GPT-style)
**Scale:** Toy model (~10-20M parameters)
**Task:** Character-level next-character prediction

### Components

1. **Tokenizer**
   - Character-level: map each unique character to integer ID
   - Vocabulary size: ~65 characters (a-z, A-Z, punctuation, space, newline)
   - Simple dictionary-based encoding/decoding

2. **Embedding Layer**
   - Token embeddings: convert character IDs to dense vectors
   - Positional embeddings: learned position encodings
   - Combined by addition

3. **Transformer Decoder Blocks** (Stack of 2-4)

   Each block contains:

   **Multi-Head Self-Attention:**
   - Query, Key, Value projections from input
   - Scaled dot-product attention: `scores = Q × K^T / sqrt(d_k)`
   - Causal masking: prevent attention to future positions
   - Multiple heads (4-8) for different attention patterns
   - Concatenate heads and project

   **Structure:**
   ```
   Input
     ↓
   Layer Norm → Multi-Head Attention → Residual Add ─┐
     ↓                                                ↓
   Layer Norm → Feedforward Network → Residual Add ──→ Output
   ```

   **Feedforward Network:**
   - Two linear layers with GELU activation
   - Dimension expansion: embed_dim → 4×embed_dim → embed_dim
   - Applied independently to each position

   **Layer Normalization:**
   - Pre-LN configuration (normalize before sub-layers)
   - Stabilizes training of deep networks

   **Residual Connections:**
   - Add input to output of each sub-layer
   - Enables gradient flow in deep networks

4. **Output Head**
   - Linear projection to vocabulary size
   - Softmax for probability distribution over next character

### Data Flow

**Training:**
- Input: "To be or not" → [token IDs] → embeddings + positions → decoder blocks → probabilities → predict " "
- Sliding context window through text
- Teacher forcing: use ground truth for all positions

**Inference:**
- Start with seed text
- Generate one character at a time
- Append to context and repeat

## Hyperparameters

Tuned for toy model running on CPU:

- **Context length:** 64 characters
- **Batch size:** 32-64
- **Embedding dimension:** 128
- **Number of layers:** 4
- **Number of attention heads:** 4
- **Feedforward dimension:** 512 (4× embed dim)
- **Learning rate:** 3e-4 (Adam optimizer)
- **Training steps:** 5,000-10,000
- **Expected training time:** Few hours on CPU

## Training

**Data Preparation:**
1. Load Shakespeare corpus (~1MB text)
2. Extract unique characters for vocabulary
3. Convert text to token IDs
4. Create batches with sliding windows

**Training Loop:**
1. Shuffle data at epoch start
2. For each batch:
   - Forward pass through model
   - Calculate cross-entropy loss
   - Backpropagation (TensorFlow.js autograd)
   - Adam optimizer step
3. Track metrics: loss, perplexity
4. Generate sample text periodically to monitor progress
5. Save checkpoints regularly

**Loss Function:**
- Cross-entropy between predicted probabilities and actual next character
- Computed at each position in sequence and summed

## Text Generation

**Sampling Strategies:**

1. **Greedy Sampling**
   - Always pick highest probability character
   - Deterministic but repetitive

2. **Temperature Sampling**
   - Scale logits by temperature T before softmax
   - T < 1.0: more confident/repetitive
   - T = 1.0: raw probabilities
   - T > 1.0: more random/creative

3. **Top-k Sampling**
   - Sample only from k most likely characters
   - Prevents very unlikely outputs

**Generation Process:**
1. Start with seed text
2. Encode to token IDs
3. Forward pass through model
4. Sample next character using strategy
5. Append and repeat

## Project Structure

```
llm-from-scratch/
├── package.json                 # Dependencies
├── tsconfig.json               # TypeScript config
├── src/
│   ├── tokenizer.ts           # Character-level tokenizer
│   ├── model/
│   │   ├── embeddings.ts      # Token + positional embeddings
│   │   ├── attention.ts       # Multi-head self-attention
│   │   ├── feedforward.ts     # MLP feedforward network
│   │   ├── decoder.ts         # Transformer decoder block
│   │   └── transformer.ts     # Full model assembly
│   ├── training/
│   │   ├── dataset.ts         # Data loading and batching
│   │   ├── trainer.ts         # Training loop
│   │   └── config.ts          # Hyperparameters
│   ├── generation/
│   │   └── sampler.ts         # Text generation strategies
│   └── utils/
│       └── helpers.ts         # Masking, metrics, etc.
├── scripts/
│   ├── train.ts               # Run training
│   └── generate.ts            # Generate text
├── data/
│   └── shakespeare.txt        # Training data
├── checkpoints/               # Saved models
└── docs/
    └── plans/                 # This document
```

## Implementation Phases

**Phase 1: Setup & Foundation**
- Initialize Node.js/TypeScript project
- Install TensorFlow.js dependencies
- Download Shakespeare dataset
- Implement tokenizer
- Create configuration

**Phase 2: Model Architecture**
- Embeddings (token + positional)
- Multi-head attention (focus area)
- Feedforward network
- Decoder block composition
- Full transformer assembly
- Causal masking helpers

**Phase 3: Training**
- Dataset loader with batching
- Training loop with metrics
- Checkpoint saving/loading
- Progress monitoring

**Phase 4: Generation**
- Sampling strategies implementation
- Interactive generation script
- Experimentation with parameters

## Development Principles

- Test each component independently
- Print tensor shapes frequently for debugging
- Start minimal (2 layers, small dimensions) then scale
- Comment math heavily, especially in attention
- Focus on understanding over optimization

## Expected Learning Outcomes

- Deep understanding of attention mechanism
- How transformers process sequential data
- Role of residual connections and layer normalization
- Training dynamics and loss curves
- Text generation strategies and their effects
- Practical experience with tensor operations

## Success Criteria

- Model trains without errors
- Loss decreases over training
- Generated text evolves from gibberish to Shakespeare-like
- Clear understanding of each component's role
- Ability to explain attention mechanism in detail
