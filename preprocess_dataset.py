"""
preprocess_dataset.py

One-time preprocessing script for LibriSpeech train-clean-100 and
validation splits. Converts raw audio to Whisper log-mel spectrograms
and tokenizes transcripts into decoder input ids. Saves results as
torch tensors so the training DataLoader never touches audio decoding.

Output layout
-------------
data/processed/
    train_features.pt     (N_train, 80, 3000)  float32
    train_input_ids.pt    (N_train, MAX_LEN)   int32
    val_features.pt       (N_val,   80, 3000)  float32
    val_input_ids.pt      (N_val,   MAX_LEN)   int32
    metadata.json         sample counts, config, timing

Usage
-----
    python preprocess_dataset.py

Run from the repo root. Expects the LibriSpeech parquet files to be
present in the HuggingFace cache at the path defined by LIBRISPEECH_CACHE.
Adjust that path if your cache location differs.
"""

import json
import time
import datetime
import multiprocessing
from pathlib import Path

import numpy as np
import torch
from datasets              import load_dataset, Audio
from transformers          import WhisperProcessor

# -----------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------

MODEL_NAME     = 'openai/whisper-tiny'
SAMPLE_RATE    = 16000
MAX_LABEL_LEN  = 448
NUM_WORKERS    = 8          # parallel workers for feature extraction

ROOT_DIR       = Path(__file__).resolve().parent
DATA_DIR       = ROOT_DIR / 'data' / 'processed'
LOGS_DIR       = ROOT_DIR / 'logs'
CKPT_DIR       = ROOT_DIR / 'checkpoints'
METRICS_DIR    = ROOT_DIR / 'metrics'

LIBRISPEECH_CACHE = (
    Path.home()
    / '.cache/huggingface/hub/datasets--librispeech_asr'
    / 'snapshots/71cacbfb7e2354c4226d01e70d77d5fca3d04ba1'
)

for d in [DATA_DIR, LOGS_DIR, CKPT_DIR, METRICS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# -----------------------------------------------------------------------
# Logger
# -----------------------------------------------------------------------

LOG_PATH    = LOGS_DIR / f'preprocess_{datetime.datetime.now().strftime("%Y%m%d_%H%M%S")}.json'
_log_buffer = []

def log(msg, level='info'):
    entry = {
        'ts'      : datetime.datetime.now().isoformat(timespec='seconds'),
        'level'   : level,
        'message' : msg,
    }
    _log_buffer.append(entry)
    with open(LOG_PATH, 'w') as f:
        json.dump(_log_buffer, f, indent=2)
    prefix = '' if level == 'info' else f'[{level.upper()}] '
    print(f'{prefix}{msg}')

# -----------------------------------------------------------------------
# Processor -- must be initialised in the main process before forking
# so each worker inherits the loaded tokenizer and feature extractor
# rather than downloading separately.
# -----------------------------------------------------------------------

def build_forced_prefix(processor):
    """
    Returns [BOS, lang_en, task_transcribe, notimestamps] as a list of
    token ids -- the forced decoder prefix for English transcription.
    """
    prompt_pairs = processor.get_decoder_prompt_ids(language='en', task='transcribe')
    bos          = processor.tokenizer.bos_token_id
    return [bos] + [tok for _, tok in prompt_pairs]


def _init_worker(dataset):
    global _worker_dataset
    _worker_dataset = dataset


def process_sample(args):
    """
    Worker function. Processes a single dataset sample into a
    (feature, input_ids) pair.

    Parameters
    ----------
    args : tuple
        (index int, processor, forced_prefix, max_label_len)

    Returns
    -------
    tuple[np.ndarray, list[int]]
        features  : (80, 3000) float32 numpy array
        input_ids : list of int, length <= MAX_LABEL_LEN
    """
    idx, processor, forced_prefix, max_label_len = args
    sample = _worker_dataset[idx]

    audio = sample['audio']['array'].astype(np.float32)

    # Audio - log-mel spectrogram padded to exactly 3000 frames
    feat = processor.feature_extractor(
        audio,
        sampling_rate=SAMPLE_RATE,
        return_tensors='np',
        padding='max_length',
        return_attention_mask=False,
    )
    features = feat.input_features[0]   # (80, 3000)

    # Text - token ids with forced prefix prepended
    text_ids = processor.tokenizer(
        sample['text'].lower(),
        return_tensors=None,
        truncation=True,
        max_length=max_label_len - len(forced_prefix),
        add_special_tokens=True,
    ).input_ids

    input_ids = forced_prefix + text_ids

    return features, input_ids


def process_split(dataset, processor, forced_prefix, split_name):
    """
    Process an entire dataset split using a multiprocessing pool.

    Parameters
    ----------
    dataset      : HuggingFace Dataset
    processor    : WhisperProcessor
    forced_prefix: list[int]
    split_name   : str   used for progress logging only

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        features  : (N, 80, 3000) float32
        input_ids : (N, MAX_LEN)  int32  padded with pad_token_id
    """
    pad_id  = processor.tokenizer.pad_token_id
    n       = len(dataset)
    args    = [(i, processor, forced_prefix, MAX_LABEL_LEN) for i in range(n)]

    log(f'{split_name}  -  processing {n:,} samples with {NUM_WORKERS} workers ...')
    t0 = time.time()

    with multiprocessing.Pool(processes=NUM_WORKERS, initializer=_init_worker, initargs=(dataset,)) as pool:
        results = []
        for i, result in enumerate(pool.imap(process_sample, args, chunksize=32)):
            results.append(result)
            if (i + 1) % 1000 == 0 or (i + 1) == n:
                elapsed  = time.time() - t0
                per_sample = elapsed / (i + 1)
                eta      = per_sample * (n - i - 1)
                eta_str  = f'{eta / 60:.1f} min' if eta >= 60 else f'{eta:.0f}s'
                log(f'  {split_name}  {i + 1:>6,} / {n:,}  '
                    f'elapsed {elapsed / 60:.1f} min  ETA {eta_str}')

    features_list, ids_list = zip(*results)

    # Stack features
    features_tensor = torch.tensor(np.stack(features_list), dtype=torch.float32)

    # Pad input_ids to uniform length then stack
    max_len    = max(len(ids) for ids in ids_list)
    ids_padded = [
        ids + [pad_id] * (max_len - len(ids))
        for ids in ids_list
    ]
    ids_tensor = torch.tensor(ids_padded, dtype=torch.int32)

    elapsed = time.time() - t0
    log(f'{split_name}  -  done in {elapsed / 60:.1f} min')
    log(f'{split_name}  -  features shape  : {list(features_tensor.shape)}')
    log(f'{split_name}  -  input_ids shape : {list(ids_tensor.shape)}')

    return features_tensor, ids_tensor


# -----------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------

if __name__ == '__main__':
    total_start = time.time()

    log(f'Model             : {MODEL_NAME}')
    log(f'Sample rate       : {SAMPLE_RATE}')
    log(f'Max label length  : {MAX_LABEL_LEN}')
    log(f'Workers           : {NUM_WORKERS}')
    log(f'Output dir        : {DATA_DIR}')
    log(f'Cache path        : {LIBRISPEECH_CACHE}')

    # ---------------------------------------------------------------
    # Load processor
    # ---------------------------------------------------------------

    log('Loading WhisperProcessor ...')
    processor     = WhisperProcessor.from_pretrained(MODEL_NAME)
    forced_prefix = build_forced_prefix(processor)
    log(f'Forced prefix     : {forced_prefix}  (len {len(forced_prefix)})')

    # ---------------------------------------------------------------
    # Load datasets from local parquet cache
    # ---------------------------------------------------------------

    log('Loading train-clean-100 from cache ...')
    train_ds = load_dataset(
        'parquet',
        data_files={'train': str(LIBRISPEECH_CACHE / 'clean/train.100/*.parquet')},
        split='train',
    )
    train_ds = train_ds.cast_column('audio', Audio(sampling_rate=SAMPLE_RATE))

    log('Loading validation split from cache ...')
    val_ds = load_dataset(
        'parquet',
        data_files={'train': str(LIBRISPEECH_CACHE / 'clean/validation/*.parquet')},
        split='train',
    )
    val_ds = val_ds.cast_column('audio', Audio(sampling_rate=SAMPLE_RATE))

    log(f'Train samples     : {len(train_ds):,}')
    log(f'Val samples       : {len(val_ds):,}')

    # ---------------------------------------------------------------
    # Process splits
    # ---------------------------------------------------------------

    train_features, train_ids = process_split(train_ds, processor, forced_prefix, 'train')
    val_features,   val_ids   = process_split(val_ds,   processor, forced_prefix, 'val')

    # ---------------------------------------------------------------
    # Save to disk
    # ---------------------------------------------------------------

    log('Saving tensors ...')

    torch.save(train_features, DATA_DIR / 'train_features.pt')
    torch.save(train_ids,      DATA_DIR / 'train_input_ids.pt')
    torch.save(val_features,   DATA_DIR / 'val_features.pt')
    torch.save(val_ids,        DATA_DIR / 'val_input_ids.pt')

    log(f'train_features.pt   : {(DATA_DIR / "train_features.pt").stat().st_size / 1e9:.2f} GB')
    log(f'train_input_ids.pt  : {(DATA_DIR / "train_input_ids.pt").stat().st_size / 1e6:.1f} MB')
    log(f'val_features.pt     : {(DATA_DIR / "val_features.pt").stat().st_size / 1e6:.1f} MB')
    log(f'val_input_ids.pt    : {(DATA_DIR / "val_input_ids.pt").stat().st_size / 1e6:.1f} MB')

    total_elapsed = time.time() - total_start

    metadata = {
        'model_name'      : MODEL_NAME,
        'sample_rate'     : SAMPLE_RATE,
        'max_label_len'   : MAX_LABEL_LEN,
        'forced_prefix'   : forced_prefix,
        'train_samples'   : len(train_ds),
        'val_samples'     : len(val_ds),
        'train_shape'     : list(train_features.shape),
        'val_shape'       : list(val_features.shape),
        'processing_time_min' : round(total_elapsed / 60, 2),
        'timestamp'       : datetime.datetime.now().isoformat(timespec='seconds'),
    }

    with open(DATA_DIR / 'metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)

    log(f'Metadata saved    : {DATA_DIR / "metadata.json"}')
    log(f'Total time        : {total_elapsed / 60:.1f} min')
    log('Preprocessing complete.')
