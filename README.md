# CMU 11-785 HW3P2: Speech Recognition with an Encoder-Decoder Transformer

An end-to-end automatic speech recognition (ASR) system: an encoder-decoder Transformer written from scratch in PyTorch that turns 80-dimensional filterbank features into text. Built for CMU 11-785: Introduction to Deep Learning (Fall 2026) and evaluated in a Kaggle competition.

**Final result: 6.42544 on the Kaggle leaderboard (rank 120, error rate, lower is better), with 6.42% character error rate and 13.17% word error rate on the validation set, using a 23.9M-parameter model trained only on `train-clean-100`.**

## Task

Given a recording represented as a sequence of 80-dimensional filterbank frames, produce its transcription.

| | |
|---|---|
| Data | LibriSpeech `train-clean-100` (train), `dev-clean` (validation), `test-clean` (test, features only) |
| Input | 80-dim filterbank features (up to 4,370 frames per utterance) |
| Output | Text transcription, tokenized with 5k BPE subwords (up to 138 tokens per transcript) |
| Metric | Error rate on the transcriptions (lower is better) |
| Constraints | Encoder-decoder Transformer from scratch, standard pre-norm architecture, at most 30M parameters, no external data or pretrained models |

The dataset is not included in this repository. It is distributed through the course Kaggle competition.

## What I implemented

The assignment is a library, `hw3lib/`, built component by component and checked against a test suite in `tests/`:

- **Data:** the ASR dataset (feature loading, normalization, SpecAugment, shifted and golden target sequences, batching with padding) on top of a provided BPE tokenizer.
- **Positional information:** sinusoidal positional encoding and rotary positional embeddings (RoPE).
- **Masks:** padding mask and causal mask.
- **Normalization:** RMSNorm.
- **Attention:** multi-head attention ported from my NumPy implementation in HW3P1 to PyTorch, with optional RoPE and QK-Norm.
- **Sublayers and layers:** self-attention, cross-attention, SwiGLU feed-forward layers, the encoder layer and the decoder layer.
- **Model:** the full `EncoderDecoderTransformer` with a convolutional front-end, an auxiliary CTC head on the encoder, and tied input and output embeddings.
- **Decoding:** greedy search and beam search.
- **Training:** the training, validation and recognition loops of the trainer.

## Model

| | Baseline configuration | Final model |
|---|---|---|
| Encoder layers | 8 | 12 |
| Decoder layers | 3 | 6 |
| Parameters | 17.6M | 23,902,480 |
| QK-Norm | no | yes |

Shared settings: pre-norm Transformer with `d_model` 256, 4 attention heads, and a feed-forward dimension of 1024. RoPE is used in both stacks, with RMSNorm and SwiGLU feed-forward layers. A convolutional front-end downsamples the filterbanks by 2 in time. The target embedding and the output layer share weights. Dropout is 0.1. An auxiliary CTC head on the encoder output is used during training only.

## Training

| | |
|---|---|
| Optimizer | AdamW, learning rate 5e-4, betas (0.9, 0.98), weight decay 0.01 |
| Schedule | 5-epoch exponential warmup, then cosine annealing |
| Loss | Cross-entropy (label smoothing 0.1) + 0.3 x CTC loss |
| Batch size | 16, with gradient accumulation of 2 (effective batch of 32) |
| Epochs | 20 |
| Precision | Mixed precision (fp16) |
| Checkpointing | Best epoch selected by validation CER |
| Decoding | Beam search with width 5 for the Kaggle submission |

**Data processing and augmentation.** Features are normalized with global mean and variance computed on the training set. SpecAugment is applied to training data only: 2 frequency masks (width up to 27) and 2 time masks (width up to 100), following the LibriSpeech policy from Park et al. (2019), without time warping.

All hyperparameters are in [`config.yaml`](config.yaml).

## Results

| Model | Val CER | Val WER | Kaggle score |
|-------|---------|---------|--------------|
| Baseline configuration (8 encoder, 3 decoder layers) | [TODO] | [TODO] | [TODO] |
| **Final model (12 encoder, 6 decoder layers, QK-Norm)** | **6.42%** | **13.17%** | **6.42544** (rank 120) |

The Kaggle score is for beam search with width 5. Greedy decoding is the same model with `beam_width = 1`; I did not record that comparison, so it is left as [TODO].

The encoder-decoder transformer test and both the greedy and beam decoding tests in `tests/` pass.

## What I learned

- Starting from the baseline configuration, I focused on the encoder first (8 to 12 layers), then deepened the decoder to 6 layers and enabled QK-Norm. [TODO: add the validation numbers for each step from W&B]
- The model is trained with two objectives at once: the decoder's cross-entropy loss and an auxiliary CTC loss (weight 0.3) on the encoder output.
- Tying the target embedding to the output layer saves parameters (about 25.2M counted naively versus 23.9M unique), which matters under a 30M budget.
- [TODO: one lesson about training stability, memory or decoding]

## Repository structure

```
.
├── hw3lib/                  # library: data, model, decoding, trainers, utils
├── tests/                   # unit tests used to verify each component
├── config.yaml              # model, data, optimizer and scheduler settings
├── Main.ipynb               # runs the tests, trains, decodes, writes the Kaggle submission
├── train.py                 # script version of the training pipeline
├── requirements.txt
├── requirements-local.txt
├── LICENSE
└── README.md
```

## Reproducing

1. Install the dependencies with `pip install -r requirements.txt` (or `requirements-local.txt` for a local machine).
2. Download the data from the course Kaggle competition.
3. Set `data.root` in `config.yaml` to the dataset location.
4. Run all cells in `Main.ipynb`, or run `python train.py`.
5. The notebook's final cells run recognition on the test set and write `results.csv` in the Kaggle format (`id,transcription`).

The tests in `tests/` can be run individually, for example `python -m tests.test_attention`.

Trained checkpoints are not included in this repository.

## License

GPL-3.0. See [LICENSE](LICENSE).