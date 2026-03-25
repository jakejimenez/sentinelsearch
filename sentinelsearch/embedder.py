"""Local video/text embedding using Qwen3-VL-Embedding-8B.

Uses the official Qwen3VLForEmbedding model class and processing pipeline
from the Qwen3-VL-Embedding repository.
"""

import logging
import sys
import time
from typing import Union

import torch
import torch.nn.functional as F
from pathlib import Path
from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    Qwen3VLPreTrainedModel,
    Qwen3VLModel,
    Qwen3VLConfig,
)
from transformers.models.qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor
from transformers.cache_utils import Cache
from transformers.utils import TransformersKwargs
from transformers.processing_utils import Unpack

logger = logging.getLogger(__name__)

# Global model instance (loaded once, reused)
_model = None
_processor = None

EMBEDDING_DIM = 4096  # Qwen3-VL-Embedding-8B native dimension (MRL: 64-4096)
MODEL_PATH = "Qwen/Qwen3-VL-Embedding-8B"


class EmbeddingError(Exception):
    """Base error for embedding failures."""


class ModelLoadError(EmbeddingError):
    """Failed to load the local model."""


class Qwen3VLForEmbedding(Qwen3VLPreTrainedModel):
    """Official Qwen3-VL embedding model wrapper."""

    config: Qwen3VLConfig

    def __init__(self, config):
        super().__init__(config)
        self.model = Qwen3VLModel(config)
        self.post_init()

    def get_input_embeddings(self):
        return self.model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.model.set_input_embeddings(value)

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        pixel_values: torch.Tensor | None = None,
        pixel_values_videos: torch.FloatTensor | None = None,
        image_grid_thw: torch.LongTensor | None = None,
        video_grid_thw: torch.LongTensor | None = None,
        cache_position: torch.LongTensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ):
        outputs = self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            cache_position=cache_position,
            **kwargs,
        )
        return outputs


def _pooling_last(hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Pool at the last non-padded token position."""
    flipped = attention_mask.flip(dims=[1])
    last_pos = flipped.argmax(dim=1)
    col = attention_mask.shape[1] - last_pos - 1
    row = torch.arange(hidden_state.shape[0], device=hidden_state.device)
    return hidden_state[row, col]


def _load_model():
    """Load Qwen3-VL-Embedding-8B into memory. Called once on first use."""
    global _model, _processor

    if _model is not None:
        return

    try:
        logger.info(f"Loading {MODEL_PATH} (this may take 30-60 seconds on first run)...")

        if torch.backends.mps.is_available():
            device = "mps"
            dtype = torch.float16
            logger.info("Using Apple Metal (MPS) backend")
        elif torch.cuda.is_available():
            device = "cuda"
            dtype = torch.bfloat16
        else:
            device = "cpu"
            dtype = torch.float32
            logger.warning("No GPU detected, inference will be slow")

        _processor = Qwen3VLProcessor.from_pretrained(MODEL_PATH, padding_side="right")
        _model = Qwen3VLForEmbedding.from_pretrained(
            MODEL_PATH,
            dtype=dtype,
            trust_remote_code=True,
        ).to(device).eval()

        logger.info(f"Model loaded on {device} ({dtype})")

    except Exception as e:
        raise ModelLoadError(f"Failed to load model: {e}")


def embed_video_chunk(chunk_path: str | Path, verbose: bool = False) -> list[float]:
    """Embed a video chunk file into a vector.

    Args:
        chunk_path: Path to a video file (mp4).
        verbose: Print debug info to stderr.

    Returns:
        List of floats (embedding vector, EMBEDDING_DIM dimensions).
    """
    _load_model()
    from qwen_vl_utils import process_vision_info

    chunk_path = Path(chunk_path)
    if not chunk_path.exists():
        raise EmbeddingError(f"Chunk file not found: {chunk_path}")

    if verbose:
        import os
        size_kb = os.path.getsize(chunk_path) / 1024
        print(f"    [verbose] embedding {size_kb:.0f}KB chunk locally", file=sys.stderr)

    try:
        t0 = time.monotonic()

        # Build conversation in official format
        conversation = [
            {"role": "system", "content": [{"type": "text", "text": "Represent the video for retrieval."}]},
            {
                "role": "user",
                "content": [
                    {
                        "type": "video",
                        "video": "file://" + str(chunk_path.resolve()),
                        "fps": 1.0,
                        "max_frames": 32,
                    },
                ],
            },
        ]

        text = _processor.apply_chat_template(
            conversation, tokenize=False, add_generation_prompt=True
        )

        # Process vision info with metadata (critical for correct grid computation)
        images, video_inputs, video_kwargs = process_vision_info(
            conversation, image_patch_size=16,
            return_video_metadata=True, return_video_kwargs=True,
        )

        # Separate video tensors from metadata
        if video_inputs is not None:
            videos, video_metadata = zip(*video_inputs)
            videos = list(videos)
            video_metadata = list(video_metadata)
        else:
            videos, video_metadata = None, None

        inputs = _processor(
            text=[text],
            images=images,
            videos=videos,
            video_metadata=video_metadata,
            return_tensors="pt",
            padding=True,
            do_resize=False,
            **video_kwargs,
        )
        # Remove mm_token_type_ids — transformers 5.x generates per-frame
        # segments that mismatch video_grid_thw (1 entry for whole video).
        # Without it, the model computes positions from token IDs directly.
        inputs.pop("mm_token_type_ids", None)
        inputs = {k: v.to(_model.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = _model(**inputs)
            embeddings = _pooling_last(outputs.last_hidden_state, inputs["attention_mask"])
            embeddings = F.normalize(embeddings, p=2, dim=-1)

        embedding = embeddings[0].cpu().float().tolist()
        elapsed = time.monotonic() - t0

        if verbose:
            print(
                f"    [verbose] dims={len(embedding)}, "
                f"inference_time={elapsed:.2f}s",
                file=sys.stderr,
            )

        return embedding[:EMBEDDING_DIM]

    except Exception as e:
        raise EmbeddingError(f"Failed to embed video chunk {chunk_path}: {e}") from e


def embed_query(text: str, verbose: bool = False) -> list[float]:
    """Embed a text query into the same vector space as video chunks.

    Args:
        text: Natural language search query.
        verbose: Print debug info to stderr.

    Returns:
        List of floats (embedding vector, EMBEDDING_DIM dimensions).
    """
    _load_model()

    try:
        t0 = time.monotonic()

        conversation = [
            {"role": "system", "content": [{"type": "text", "text": "Retrieve videos relevant to the query."}]},
            {"role": "user", "content": [{"type": "text", "text": text}]},
        ]

        prompt = _processor.apply_chat_template(
            conversation, tokenize=False, add_generation_prompt=True
        )

        inputs = _processor(
            text=[prompt],
            return_tensors="pt",
            padding=True,
        )
        inputs = {k: v.to(_model.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = _model(**inputs)
            embeddings = _pooling_last(outputs.last_hidden_state, inputs["attention_mask"])
            embeddings = F.normalize(embeddings, p=2, dim=-1)

        embedding = embeddings[0].cpu().float().tolist()
        elapsed = time.monotonic() - t0

        if verbose:
            print(
                f"  [verbose] query embedding: dims={len(embedding)}, "
                f"inference_time={elapsed:.2f}s",
                file=sys.stderr,
            )

        return embedding[:EMBEDDING_DIM]

    except Exception as e:
        raise EmbeddingError(f"Failed to embed query '{text}': {e}") from e


def validate_setup() -> bool:
    """Validate that the model can be loaded and produces correct embeddings.

    Returns:
        True if setup is valid.
    """
    try:
        _load_model()

        test_emb = embed_query("test query")
        if len(test_emb) != EMBEDDING_DIM:
            raise EmbeddingError(
                f"Expected {EMBEDDING_DIM}-dim embedding, got {len(test_emb)}"
            )

        logger.info(f"Validation passed: {EMBEDDING_DIM}-dim embeddings")
        return True

    except Exception as e:
        raise EmbeddingError(f"Setup validation failed: {e}") from e
