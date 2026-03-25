# SentinelSearch

Semantic search over video footage. Type what you're looking for, get a trimmed clip back. Fully local — no API keys, no cloud, no cost.

Based on [SentrySearch](https://github.com/ssrajadh/sentrysearch) by Soham Rajadhyaksha.

## How it works

SentinelSearch splits your videos into overlapping chunks, embeds each chunk directly as video using Qwen3-VL-Embedding-8B running locally on your machine, and stores the vectors in a local ChromaDB database. When you search, your text query is embedded into the same vector space and matched against the stored video embeddings. The top match is automatically trimmed from the original file and saved as a clip.

## Getting Started

1. Clone and install:

```bash
git clone https://github.com/jacobjimenez/sentinelsearch.git
cd sentinelsearch
python3 -m venv venv && source venv/bin/activate
pip3 install -e .
```

2. Validate your setup:

```bash
sentinelsearch init
```

This downloads the Qwen3-VL-Embedding-8B model (~18 GB on first run) and validates it produces correct embeddings.

3. Index your footage:

```bash
sentinelsearch index /path/to/footage
```

4. Search:

```bash
sentinelsearch search "red truck running a stop sign"
```

ffmpeg is required for video chunking and trimming. If you don't have it system-wide, the bundled `imageio-ffmpeg` is used automatically.

## Usage

### Init

```bash
$ sentinelsearch init
Checking local model setup...
This will download ~18 GB on first run.

Setup complete. Model loaded — producing 4096-dim embeddings.
Run `sentinelsearch index <directory>` to get started.
```

### Index footage

```bash
$ sentinelsearch index /path/to/footage
Indexing file 1/3: front_2024-01-15_14-30.mp4 [chunk 1/4]
Indexing file 1/3: front_2024-01-15_14-30.mp4 [chunk 2/4]
...
Indexed 12 new chunks from 3 files. Total: 12 chunks from 3 files.
```

Options:

- `--chunk-duration 30` — seconds per chunk
- `--overlap 5` — overlap between chunks
- `--no-preprocess` — skip downscaling/frame rate reduction
- `--target-resolution 480` — target height in pixels for preprocessing
- `--target-fps 5` — target frame rate for preprocessing
- `--no-skip-still` — embed all chunks, even ones with no visual change

### Search

```bash
$ sentinelsearch search "red truck running a stop sign"
  #1 [0.87] front_2024-01-15_14-30.mp4 @ 02:15-02:45
  #2 [0.74] left_2024-01-15_14-30.mp4 @ 02:10-02:40
  #3 [0.61] front_2024-01-20_09-15.mp4 @ 00:30-01:00

Saved clip: ~/sentinelsearch_clips/match_front_2024-01-15_14-30_02m15s-02m45s.mp4
```

Options: `--results N`, `--output-dir DIR`, `--no-trim` to skip auto-trimming.

### Stats

```bash
$ sentinelsearch stats
Total chunks:  47
Source files:  12
```

### Verbose mode

Add `--verbose` to either command for debug info (embedding dimensions, inference times, similarity scores).

## How is this possible?

Qwen3-VL-Embedding-8B can natively embed video — raw video frames are projected into the same 4096-dimensional vector space as text queries. There's no transcription, no frame captioning, no text middleman. A text query like "red truck at a stop sign" is directly comparable to a 30-second video clip at the vector level. This is what makes semantic search over hours of footage practical, entirely on your own hardware.

## Cost

$0. Everything runs locally. No API calls, no usage fees, no rate limits.

Indexing 1 hour of footage takes ~15-25 minutes on an Apple M4 Max (64GB). Search queries return in under a second.

## Limitations & Future Work

- **No audio understanding** — the model processes video frames only. Queries like "someone yelling" won't work. This will be addressed in a future multi-model version (Whisper + CLAP).
- **Temporal motion understanding** — "car cuts me off" may not work as well as more specific queries like "white sedan merging into my lane from the right."
- **Still-frame detection is heuristic** — it uses JPEG file size comparison across sampled frames. Disable with `--no-skip-still` if needed.
- **First-run model download** — ~18 GB download on first use via HuggingFace.

## Compatibility

This works with any footage in mp4 format. The directory scanner recursively finds all `.mp4` files regardless of folder structure.

## Requirements

- Python 3.10+
- `ffmpeg` on PATH, or use bundled ffmpeg via `imageio-ffmpeg` (installed by default)
- ~18 GB disk space for the model
- ~18 GB RAM during inference (Apple M4 Max 64GB recommended)
