# whisper-tiny-medusa

An empirical investigation into whether Medusa speculative decoding heads can be
applied to Whisper Tiny to achieve faster transcription on constrained hardware —
phones, edge devices, and CPUs — where autoregressive decode latency matters most.
The only published Whisper-Medusa work (aiOla, 2024) targets Whisper Large exclusively.
This project asks whether the approach scales down to the smallest model in the family,
and specifically whether Tiny's compressed representations carry enough signal to make
speculation viable.

---

## Overview

Medusa speculative decoding attaches lightweight prediction heads to a frozen language
model backbone. At each decode step, the heads propose multiple candidate continuations
in parallel. A single verification pass then accepts or rejects each candidate using
the backbone's own distribution. When the acceptance rate is high enough, multiple
tokens are committed per backbone call, reducing the number of autoregressive steps
and cutting end-to-end latency.

The technique was designed for decoder-only models and demonstrated primarily on large
language models. Applying it to Whisper introduces two complications: the
encoder-decoder architecture requires broadcasting encoder KV cache across the
verification tree, and the compressed representations of a small model may not carry
enough predictive signal to sustain a useful acceptance rate. The second question is
the central research question of this project.

Whisper Tiny has a 4-layer decoder with 384-dim hidden states and 37.7M total
parameters. Whisper Large, the model aiOla used, has a 1280-dim decoder. Whether
Tiny's representations are sufficient for reliable next-token speculation is genuinely
unknown prior to this experiment.

---

## Key Finding

> Whisper Tiny's 384-dim 4-layer decoder representations are **insufficient** for
> reliable Medusa speculative decoding. Head 1 (predicting t+1) peaked at **51.6%**
> acceptance rate after 10 epochs on 50% of LibriSpeech train-clean-100, well below
> the ~65% threshold required for a net latency reduction. The result is a clean
> negative: the representational capacity of Tiny sits below the minimum viable
> threshold for this technique.

The finding is itself informative. It establishes that Medusa requires a minimum hidden
state capacity to be effective, and provides a data point for where that threshold lies
within the Whisper model family.

---

## Method

### Architecture

The backbone is Whisper Tiny loaded from HuggingFace (`openai/whisper-tiny`), with all
parameters frozen. Two Medusa heads are attached to the final decoder hidden state:

| Component         | Details                                              |
|-------------------|------------------------------------------------------|
| Backbone          | WhisperForConditionalGeneration, all params frozen   |
| Head 1            | Linear(384, 51865, bias=False) - predicts token t+1  |
| Head 2            | Linear(384, 51865, bias=False) - predicts token t+2  |
| Trainable params  | 39,832,320 (heads only)                              |
| Frozen params     | 37,760,640 (backbone)                                |

Each head is an independent projection with its own learned weights. Weight tying to
`backbone.proj_out` was attempted first but destabilised training: the frozen
projection expects activations in the distribution produced by the backbone's own
final layer, and learned intermediate transforms distort that distribution in ways that
produce inverted loss behaviour (Head 1 loss higher than Head 2, which is impossible
under correct targets). Independent heads with random initialisation resolved this.

The backbone runs under `torch.no_grad()` throughout training. Hidden states are
detached from the backbone computation graph but remain valid inputs to the head
projections, which do carry gradients.

### Training

Heads are trained with teacher-forced cross-entropy. At each decoder position t, Head k
is trained to predict the ground-truth token at position t+k+1. The backbone's own
predictions are not used as targets — the heads learn directly from the ground-truth
transcript.

```
Loss = CE(head_1_logits[:, :T-1, :], targets[:, 1:])
     + CE(head_2_logits[:, :T-2, :], targets[:, 2:])
```

Padding positions are masked with `ignore_index=-100`. The forced decoder prefix
(BOS, language token, task token, notimestamps) is excluded from acceptance rate
evaluation since those positions are identical across all English transcription
sequences and would inflate the result.

No KL divergence regularisation against the backbone distribution is used. With a
frozen backbone the heads are pure classifiers on fixed representations; KL is only
motivated when fine-tuning the backbone jointly.

| Hyperparameter  | Value              |
|-----------------|--------------------|
| Optimiser       | AdamW              |
| Learning rate   | 3×10⁻⁴ / 8×10⁻⁴   |
| Weight decay    | 1×10⁻⁴             |
| Batch size      | 8                  |
| Epochs          | 2, 10, 20 (sweep)  |
| Device          | Apple M1 Max, MPS  |

### Data Pipeline

Audio preprocessing (log-mel spectrogram extraction) and tokenisation are separated
from training via a one-time preprocessing script (`preprocess_dataset.py`). The
script uses 8 parallel workers to process all 28,539 LibriSpeech train-clean-100
samples in approximately 5 minutes, saving results as torch tensors. The training
DataLoader then reads pre-computed tensors directly, eliminating audio decoding
overhead from the training loop entirely.

| Split                      | Samples | Size on disk |
|----------------------------|---------|--------------|
| train-clean-100 (features) | 28,539  | 27.4 GB      |
| train-clean-100 (ids)      | 28,539  | 10.7 MB      |
| validation (features)      | 2,703   | 2.6 GB       |
| validation (ids)           | 2,703   | 1.4 MB       |

Training runs used between 25% and 100% of the training split depending on the
experiment. Memory-mapped tensor loading (`mmap=True`) is used for features to avoid
loading 27GB into unified memory.

### Acceptance Rate Evaluation

For each non-padding content token position in the validation set, the head's top-1
prediction is compared against the ground-truth token at the corresponding future
offset. Acceptance rate is reported as the fraction of positions where the head's
prediction is correct.

```
acceptance_rate_k = correct_k / total_content_positions
```

The forced prefix positions are excluded from the denominator. The combined acceptance
rate is the geometric mean across both heads, which reflects the joint probability
that both heads accept simultaneously — the condition required for two tokens to be
committed in a single speculative step.

---

## Experimental Runs

### Run 1 - Initial viability check (2 epochs, 50% data, LR 3e-4)

Weight tying to `proj_out` was in use. Losses were inverted (Head 1 higher than
Head 2), indicating a training bug from distribution mismatch between the frozen
projection and learned transforms. Results discarded.

### Run 2 - Independent heads (2 epochs, 25% data, LR 3e-4)

| Metric                          | Value   |
|---------------------------------|---------|
| Head 1 train loss               | 3.4218  |
| Head 1 val loss                 | 3.6283  |
| Head 2 train loss               | 5.7224  |
| Head 2 val loss                 | 5.8347  |
| Head 1 acceptance rate          | 46.75%  |
| Head 2 acceptance rate          | 23.95%  |
| Combined acceptance (geo mean)  | 33.46%  |
| Training time                   | 13.5 min|

Losses now correctly ordered (Head 1 lower than Head 2). Acceptance rate below the
marginal threshold. Val loss closely tracks train loss — no overfitting at 25% data.

### Run 3 - Extended training (10 epochs, 50% data, LR 3e-4)

| Metric                          | Value   |
|---------------------------------|---------|
| Head 1 acceptance rate          | 51.61%  |
| Head 2 acceptance rate          | 25.19%  |
| Combined acceptance (geo mean)  | 36.06%  |
| Final train loss (total)        | 5.5727  |
| Final val loss (total)          | 9.9462  |
| Training time                   | 67.5 min|

Head 1 improved from 46.75% to 51.61% over 8 additional epochs — a 5 point gain with
strongly diminishing returns. Val loss diverging from train loss indicates overfitting
on the 50% subset. The trajectory suggests the ceiling is set by representational
capacity rather than data or training budget.

### Run 4 - Full data, higher LR (20 epochs, 100% data, LR 8e-4)

Stopped at epoch 5 due to continued loss divergence. Train and val losses diverging
further from epoch 1, not converging. Terminated early.

| Metric                | Epoch 5 value |
|-----------------------|---------------|
| Head 1 train loss     | 5.2939        |
| Head 1 val loss       | 7.8600        |
| Head 2 train loss     | 8.5718        |
| Head 2 val loss       | 11.0199       |

---

## Decision Gate

The viability thresholds defined at project outset:

| Head 1 Acceptance Rate | Signal                                                    |
|------------------------|-----------------------------------------------------------|
| >= 65%                 | Proceed to speculative decoding loop implementation       |
| 55 - 65%               | Marginal - investigate before committing to Phase 2       |
| < 55%                  | Negative result - representations insufficient            |

**Result: 51.61% - below the marginal threshold. Negative result confirmed.**

The heads did not approach the marginal zone across any training configuration tested.
The acceptance rate trajectory from run 2 to run 3 (46.75% to 51.61% over 8 epochs)
shows diminishing returns inconsistent with eventual convergence to viable rates.

---

## Implementation Notes

**Weight tying failure.** The natural approach of tying Medusa head projections to
`backbone.proj_out` failed. The frozen projection is calibrated to activations in the
distribution produced by the backbone's own final layer. A learned linear transform
applied before the frozen projection distorts those activations, and the gradient
signal for Head 1 (sharper, more concentrated targets) diverges faster and harder
under that miscalibration than Head 2 (softer, higher-entropy targets). The symptom
is Head 1 loss exceeding Head 2 loss, which is impossible under correct target
construction. Independent heads with standard random initialisation are the correct
approach.

**MPS memory pressure.** Storing 28,539 pre-computed spectrograms at (80, 3000)
float32 requires 27.4GB. Loading the full tensor into unified memory while MPS is
actively training causes the OS paging system to compete with the GPU, producing Metal
command buffer errors. Memory-mapped loading (`torch.load(..., mmap=True)`) combined
with cloning a fraction of the dataset into RAM for each run resolves this.

**Data pipeline separation.** Audio decoding and mel spectrogram extraction on CPU is
slow enough that it dominates training time when done inline. Separating preprocessing
into a one-time script reduces per-epoch data loading overhead to near zero and allows
MPS to run without stalling on CPU-bound data work.

---

## Repository Structure

```
whisper-tiny-medusa/
  notebooks/
    viability_check.ipynb        Model definition, training loop, acceptance rate eval
  preprocess_dataset.py          One-time audio preprocessing, saves tensors to disk
  data/
    processed/                   Pre-computed tensors (gitignored, ~30GB)
      train_features.pt
      train_input_ids.pt
      val_features.pt
      val_input_ids.pt
      metadata.json
  checkpoints/                   Head state dicts per run (gitignored)
  metrics/                       JSON results per run (gitignored)
  logs/                          Structured JSON logs per session (gitignored)
  environment.yml
  README.md
  .gitignore
```

Each run saves to a timestamped folder under `metrics/` containing:
- `viability_results.json` - config, training metrics, and acceptance rates

Each session writes a structured JSON log to `logs/{RUN_NAME}.json` recording
every log call with timestamp and level.

---

## Setup

```bash
conda env create -f environment.yml
conda activate whisper-medusa
python -m ipykernel install --user --name whisper-medusa --display-name "whisper-medusa"
```

Run preprocessing before opening the notebook:

```bash
python preprocess_dataset.py
```

The script expects LibriSpeech parquet files in the HuggingFace cache. Adjust
`LIBRISPEECH_CACHE` in the script if your cache path differs. Download the required
splits with:

```bash
hf auth login
hf download --repo-type dataset librispeech_asr --include "clean/train.100/*" \
    --include "clean/validation/*" \
    --local-dir ~/.cache/huggingface/hub/datasets--librispeech_asr/snapshots/<snapshot_id>
```

---

## Dependencies

- Python 3.11
- PyTorch >= 2.2.0 (MPS supported on Apple Silicon)
- torchaudio >= 2.2.0
- transformers >= 4.40.0
- datasets >= 2.18.0
- numpy >= 1.26.0
- soundfile >= 0.12.1
- librosa >= 0.10.1
- jiwer >= 3.0.4
- Jupyter

Full pinned versions in `environment.yml`.

---

## Related Work

- **Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads**
  (Cai et al., 2024) - the original Medusa paper demonstrating the technique on
  Vicuna and other large decoder-only models.

- **Whisper-Medusa** (aiOla, 2024) - the only published application of Medusa to
  Whisper, targeting Whisper Large-v2 with 1280-dim hidden states. The positive result
  on Large and the negative result here together bracket the representational capacity
  threshold for Medusa viability within the Whisper family.

- **Whisper** (Radford et al., 2022) - the base model. Tiny was trained from scratch
  on 680,000 hours of weakly supervised audio, not distilled from larger variants.

- **DistilWhisper** (Gandhi et al., 2023) - demonstrates that distillation from Large
  can outperform directly-trained smaller models on English, a counterexample to the
  assumption that data abundance eliminates the advantage of distillation.