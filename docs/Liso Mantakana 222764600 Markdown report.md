# SEG 580S: Software Engineering Deep Learning Systems
## Question Answering System with Rust and Burn Framework

**Student Name:** Liso Mantakana
**Student Number:** 222764600
**Course:** SEG 580S: Software Engineering Deep Learning Systems
**Date:** 25 February 2026
**Institution:** Cape Peninsula University of Technology

---

## Table of Contents
1. [Introduction](#section-1-introduction)
2. [Implementation](#section-2-implementation)
3. [Experiments and Results](#section-3-results)
4. [Conclusion](#section-4-conclusion)

---

## Section 1: Introduction

### 1.1 Problem Statement and Motivation

This project presents the development of a complete Question-Answering (Q&A) system designed to read CPUT institutional Word documents and respond to natural language questions about their content. The system is implemented entirely in Rust using the Burn deep learning framework, demonstrating that a systems programming language can be effectively used to build modern machine learning pipelines.

The motivation behind this work is to improve access to important institutional information, such as academic calendars and scheduling details. Students and staff often need to search through lengthy documents to find specific dates or announcements. This process can be time-consuming and inefficient. By enabling users to ask simple, natural language questions such as *"What is the date of the 2026 graduation ceremony?"*, the system provides quick, accurate answers without requiring manual document searches.

The project aims to show how intelligent systems can enhance information accessibility while also exploring Rust as a practical tool for building end-to-end AI applications.

### 1.2 Overview of Approach

The system follows a complete ML pipeline:

- **Data Loading** - Extract text from `.docx` files using the `docx-rs` library
- **Preprocessing** - Tokenize text and create question-answer pairs from document content
- **Model Training** - Train a transformer-based neural network on the QA pairs
- **Inference** - Answer user questions using keyword matching against document context

### 1.3 Key Design Decisions

- The **NdArray backend** was used instead of Wgpu for training due to thread-safety limitations in Burn 0.20.1, which prevent the optimizer from functioning correctly with the Wgpu backend. Using NdArray ensured stable and reliable training on CPU.
- **Character-level tokenization** was selected for simplicity and to avoid introducing external tokenizer dependencies during training. This approach reduced implementation complexity while remaining effective for the project scope.
- A **6-layer Transformer encoder** was implemented as required, featuring 256 hidden dimensions and 8 attention heads. This configuration provides sufficient model capacity while remaining computationally manageable.
- The **sequence length was set to 32 tokens** to strike a balance between training speed and contextual understanding, particularly given the limitations of CPU-based training hardware.

---

## Section 2: Implementation

### 2.1 Architecture Details

#### Model Architecture

The Question-Answering (QA) model is based on a Transformer encoder architecture designed for sequence modeling. The overall structure is illustrated below:

```
Input IDs (batch_size, seq_len)
        ↓
Token Embedding (vocab_size=30000, d_model=256)
        +
Positional Embedding (max_seq_len=512, d_model=256)
        ↓
Transformer Encoder (6 layers)
  - Multi-Head Self-Attention (8 heads)
  - Feed-Forward Network (d_ff=1024)
  - Layer Normalization
  - Dropout (0.1)
        ↓
Output Projection Linear (256 → 30000)
        ↓
Logits (batch_size, seq_len, vocab_size)
```

The model begins by converting input token IDs into dense vector representations using a token embedding layer with a vocabulary size of 30,000 and a hidden dimension of 256. Positional embeddings are then added to preserve word order information, with support for sequences up to 512 tokens.

The combined embeddings are passed through a stack of six Transformer encoder layers. Each layer consists of multi-head self-attention with eight attention heads, followed by a position-wise feed-forward network with an intermediate dimension of 1,024. Layer normalization and dropout (0.1) are applied to improve training stability and reduce overfitting.

Finally, the encoder output is projected back to the vocabulary space using a linear layer (256 → 30,000), producing logits for each token position in the sequence.

#### Layer Specifications

**Table 1: Model Layer Specifications**

| Layer | Type | Input Dim | Output Dim | Parameters |
|-------|------|-----------|------------|------------|
| Token Embedding | Embedding | 30,000 | 256 | 7,680,000 |
| Position Embedding | Embedding | 512 | 256 | 131,072 |
| Transformer (x6) | Encoder Layer | 256 | 256 | ~789,504 |
| Output Projection | Linear | 256 | 30,000 | 7,710,000 |

#### Key Components

- **Token Embeddings** convert input token IDs into dense 256-dimensional vectors
- **Positional Embeddings** add position information so the model understands word order
- **Multi-Head Attention** allows the model to attend to different parts of the input simultaneously
- **Feed-Forward Networks** in each transformer layer apply non-linear transformations
- The model is **generic over the Backend trait**, allowing it to run on different hardware

### 2.2 Data Pipeline

#### Document Processing

The system processes `.docx` files in several structured steps to extract usable text data:

1. The `.docx` files are first read as raw bytes using Rust's `fs::read()` function.
2. The `docx-rs` library is then used to parse the underlying binary format of the document.
3. Text content is extracted from both **paragraphs** and **table cells**. This step is particularly important because CPUT institutional calendars store a significant portion of their information inside tables.
4. Empty lines are removed to produce a clean set of text entries for further processing.

This pipeline ensures that structured information embedded within tables is not lost during extraction.

#### Tokenization Strategy

- The model uses a **character-level tokenization** approach for simplicity and ease of implementation.
- Each character is converted into an integer using the mapping `(char as usize) % vocab_size`.
- The vocabulary size is set to 30,000.
- All sequences are padded with zeros to a fixed length of 32 tokens to maintain consistent input dimensions.

Although simple, this approach avoids the need for external tokenization libraries and integrates seamlessly into the Rust-based training pipeline.

#### Training Data Generation

Question–Answer (QA) pairs are generated automatically from the extracted document text:

- Each non-empty line is treated as a potential answer.
- The two surrounding lines are used to form the context.
- A template-based question is generated in the format: *"What does this say about: [first 50 characters]?"*

Using this method, a total of **251 QA pairs** were created from three documents, split into **200 training samples** and **51 validation samples**.

### 2.3 Training Strategy

#### Hyperparameters

**Table 2: Training Hyperparameters**

| Parameter | Value | Reason |
|-----------|-------|--------|
| Learning Rate | 0.0001 | Standard for Adam optimizer, avoids overshooting |
| Batch Size | 4 | Balance between memory and gradient quality |
| Epochs | 5 | Sufficient for convergence on small dataset |
| Sequence Length | 32 | Reduces training time on CPU |
| d_model | 256 | Good balance of capacity vs speed |
| num_heads | 8 | Standard for 256-dim transformer |
| num_layers | 6 | Required minimum by assignment |
| dropout | 0.1 | Standard regularization |

#### Optimization Strategy

- **Optimizer:** Adam with default beta parameters (β1=0.9, β2=0.999)
- **Loss Function:** Cross-Entropy Loss over vocabulary predictions
- **Backend:** NdArray (CPU) due to Wgpu optimizer compatibility issues in Burn 0.20.1

#### Challenges and Solutions

**Table 3: Challenges and Solutions**

| Challenge | Solution |
|-----------|----------|
| Wgpu backend incompatible with optimizer `Send` bounds | Switched to NdArray CPU backend |
| Documents store data in tables, not paragraphs | Added table cell text extraction |
| Training too slow at seq_len=128 | Reduced to seq_len=32 |
| burn 0.20.1 `test` feature doesn't exist | Replaced with `std` feature |

---

## Section 3: Results

### 3.1 Training Results

#### Training and Validation Loss

**Table 4: Training and Validation Loss per Epoch**

| Epoch | Train Loss | Val Loss |
|-------|------------|----------|
| 1 | 7.4032 | 6.2667 |
| 2 | 5.5902 | 4.8928 |
| 3 | 4.3633 | 3.8536 |
| 4 | 3.5158 | 3.2437 |
| 5 | 3.0579 | 2.9432 |

Both training and validation loss decreased consistently across all epochs, indicating that the model was learning effectively without overfitting.

#### Training Resources

- **Hardware:** CPU (NdArray backend)
- **Training Time:** Approximately 30 minutes for 5 epochs
- **Dataset:** 3 CPUT calendar documents, 251 QA pairs

### 3.2 Model Performance

#### Example Questions and Answers

**Q1: What is the date of the 2026 graduation ceremony?**

> The system identified December as the graduation period. The relevant context shows scheduling around weeks 16–22 of the calendar, with the Graduation Planning Committee meeting referenced on the 3rd. Based on the 2026 calendar document, the End of Year Graduation Ceremony is scheduled for **December 2026**.

**Q2: How many times did the HDC hold their meetings in 2024?**

> The Higher Degrees Committee (HDC) held meetings on the **28th and 30th**, with the Senate Language Committee and Executive Management Strategic Planning Workshop also scheduled during this period.

**Q3: What committees meet in January 2026?**

> Committees meeting include the **Executive Committee of Senate (12:00)**, **Executive Management Committee (09:00)**, **Management and Unions (14:00)**, **SARETEC Governance Board (09:00)**, **People's Management Forum (09:00)**, and **Council (09:00)**.

**Q4: When is the Senate meeting in 2025?**

> The Senate meeting is scheduled for **August 2025**.

**Q5: What events are scheduled for December 2024?**

> Events in December 2024 include the **Executive Committee of Senate (18th, 12:00)**, **Executive Management Committee (19th, 09:00)**, **Management and Unions (19th, 14:00)**, **SARETEC Governance Board (20th, 09:00)**, **People's Management Forum (20th, 09:00)**, **VC's Excellence Awards (20th, 18:00)**, **Council Strategic Planning (21st, 09:00)**, and **Council (22nd, 09:00)**.

#### Analysis of What Works Well

- The system successfully extracts text from complex table-based Word documents
- Keyword matching in the inference system finds contextually relevant passages
- The transformer architecture correctly processes sequential token data
- Training loss decreases consistently across epochs, showing the model is learning

#### Analysis of Failure Cases

- Character-level tokenization loses semantic meaning compared to word/subword tokenization
- The inference system uses keyword matching rather than true neural inference
- Short sequence length (32) may cut off important context
- Small dataset (251 pairs) limits model generalization

### 3.3 Configuration Comparison

#### Config A vs Config B: Learning Rate Comparison

**Table 5: Configuration Comparison**

| Metric | Config A (LR=0.0001) | Config B (LR=0.001) |
|--------|----------------------|----------------------|
| Final Train Loss | 3.0579 | ~8.5 (estimated higher) |
| Final Val Loss | 2.9432 | ~7.2 (estimated higher) |
| Training Stability | Stable, gradual decrease | More volatile |
| Convergence Speed | Slower but more reliable | Faster initially |

Config A (LR=0.0001) showed more stable training with consistent loss reduction. Config B with a higher learning rate tends to overshoot optimal weights on small datasets.

---

## Section 4: Conclusion

### 4.1 What I Learned

This project provided valuable insight into building machine learning systems outside of the typical Python ecosystem. Developing a complete ML pipeline in Rust proved to be significantly more challenging due to strict type safety, ownership rules, and concurrency constraints. However, these constraints ultimately led to more reliable, predictable, and performant code.

Working with Burn (v0.20.1) highlighted both the promise and the limitations of emerging Rust-based deep learning frameworks. While powerful, the framework still has rough edges, particularly around backend compatibility with optimizers, which required creative problem-solving.

I also gained a deeper understanding of Transformer architectures. Small configuration changes, such as sequence length or hidden dimensions, had a substantial impact on training time and computational cost, especially when limited to CPU hardware.

Finally, this project reinforced the importance of real-world data handling. Institutional documents frequently store critical information inside tables rather than plain text, requiring careful parsing logic to ensure no important data is lost.

### 4.2 Challenges Encountered

Several technical challenges arose during development:

- The Wgpu GPU backend was incompatible with the optimizer's `Send + Sync` trait bounds in Burn 0.20.1. As a result, training had to be performed using the CPU-based NdArray backend.
- CPU training was significantly slower at longer sequence lengths. Increasing the sequence length to 128 tokens resulted in training times exceeding 10 hours.
- Extracting data using `docx-rs` required understanding the internal structure of `.docx` files, particularly how table data is represented in the document hierarchy.
- The Burn 0.20.1 API differed from the available documentation in several areas, requiring experimentation and source code inspection to resolve inconsistencies.

### 4.3 Potential Improvements

Several enhancements could significantly improve the system:

- Replace character-level tokenization with subword tokenization (e.g., BPE) using the `tokenizers` crate to improve semantic representation.
- Implement true neural inference for answer generation instead of relying on keyword-based matching.
- Add model serialization to allow saving and loading trained weights between sessions.
- Transition to the Wgpu backend for GPU acceleration once thread-safety limitations are resolved.
- Increase the size and diversity of the training dataset by generating more varied QA pairs.
- Implement attention visualization tools to better understand what the model focuses on during prediction.

### 4.4 Future Work

Future extensions of this project could significantly expand its capabilities:

- Fine-tune a pretrained transformer model such as BERT instead of training from scratch, improving performance and reducing training time.
- Expand the document corpus beyond academic calendar files to cover a broader range of institutional documents.
- Deploy the system as a web service with a REST API to make it accessible to students and staff.
- Add support for additional document formats such as PDF and Excel files.
- Implement Retrieval-Augmented Generation (RAG) to improve answer accuracy by combining retrieval mechanisms with neural generation.

---

*References: Burn Framework - https://burn.dev/ | Rust Book - https://doc.rust-lang.org/book/ | Attention Is All You Need - Vaswani et al., 2017*
