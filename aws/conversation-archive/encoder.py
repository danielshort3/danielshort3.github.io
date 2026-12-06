"""Single-query CPU inference for the archive's pinned Nomic BERT embedding model."""

from pathlib import Path

import numpy as np
from tokenizers import Tokenizer


HIDDEN_SIZE = 768
HEADS = 12
HEAD_SIZE = HIDDEN_SIZE // HEADS
LAYERS = 12
CONTEXT_TOKENS = 2048
MAX_QUERY_CHARS = 1024
ATTENTION_BLOCK = 64
LAYER_NORM_EPSILON = np.float32(1e-12)

_LAYER_TENSORS = (
    "attn_qkv.weight", "attn_output.weight", "ffn_gate.weight", "ffn_up.weight",
    "ffn_down.weight", "attn_output_norm.weight", "attn_output_norm.bias",
    "layer_output_norm.weight", "layer_output_norm.bias",
)


def _normalize_rows(states, weight, bias):
    states -= states.mean(axis=1, keepdims=True)
    variance = np.einsum("ij,ij->i", states, states) / states.shape[1]
    states /= np.sqrt(variance[:, None] + LAYER_NORM_EPSILON)
    states *= weight
    states += bias
    return states


def _linear(states, weights):
    # Keep the shipped matrices in float16 between calls and run each product in BLAS float32.
    return np.matmul(states, weights.T, dtype=np.float32)


def _apply_rotary(heads, cosines, sines):
    left, right = np.split(heads, 2, axis=-1)
    rotated_left = left * cosines - right * sines
    right[:] = left * sines + right * cosines
    left[:] = rotated_left


def _attention(states, layer, cosines, sines):
    length = len(states)
    packed = _linear(states, layer["attn_qkv.weight"])
    query, key, value = packed.reshape(length, 3, HEADS, HEAD_SIZE).transpose(1, 2, 0, 3)
    _apply_rotary(query, cosines, sines)
    _apply_rotary(key, cosines, sines)
    context = np.empty((HEADS, length, HEAD_SIZE), dtype=np.float32)
    transposed_key = key.transpose(0, 2, 1)
    # Queries can be divided into blocks. Every block still attends to the whole sequence.
    for start in range(0, length, ATTENTION_BLOCK):
        block = slice(start, start + ATTENTION_BLOCK)
        scores = query[:, block] @ transposed_key
        scores *= np.float32(HEAD_SIZE ** -0.5)
        scores -= scores.max(axis=-1, keepdims=True)
        np.exp(scores, out=scores)
        scores /= scores.sum(axis=-1, keepdims=True)
        np.matmul(scores, value, out=context[:, block])
    merged = context.transpose(1, 0, 2).reshape(length, HIDDEN_SIZE)
    return _linear(merged, layer["attn_output.weight"])


def _feed_forward(states, layer):
    gate = _linear(states, layer["ffn_gate.weight"])
    # Large negative gate values converge to zero as the sigmoid denominator grows.
    with np.errstate(over="ignore"):
        gate /= 1 + np.exp(-gate)
    gate *= _linear(states, layer["ffn_up.weight"])
    return _linear(gate, layer["ffn_down.weight"])


class Encoder:
    """Use the saved local tokenizer and GGUF-derived weights without a model service."""

    def __init__(self, weights_path: str | Path, tokenizer_path: str | Path):
        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self.tokenizer.no_padding()
        self.tokenizer.enable_truncation(max_length=CONTEXT_TOKENS)
        with np.load(weights_path, allow_pickle=False) as model:
            self.word_embeddings = model["token_embd.weight"]
            self.token_type = model["token_types.weight"][0]
            self.embedding_scale = model["token_embd_norm.weight"]
            self.embedding_bias = model["token_embd_norm.bias"]
            self.layers = [
                {name: model[f"blk.{i}.{name}"] for name in _LAYER_TENSORS}
                for i in range(LAYERS)
            ]
        self.inv_frequency = np.float32(1000) ** (
            -np.arange(0, HEAD_SIZE, 2, dtype=np.float32) / HEAD_SIZE
        )

    def encode(self, text: str) -> np.ndarray:
        """Return the L2-normalized float32 search query, including [CLS] and [SEP] in mean pooling."""
        if not isinstance(text, str) or not 1 <= len(text.strip()) <= MAX_QUERY_CHARS:
            raise ValueError("Enter a search query of 1 to 1,024 characters.")
        ids = self.tokenizer.encode("search_query: " + text.strip()).ids
        states = self.word_embeddings[ids].astype(np.float32)
        states += self.token_type
        _normalize_rows(states, self.embedding_scale, self.embedding_bias)
        angles = np.arange(len(ids), dtype=np.float32)[:, None] * self.inv_frequency
        cosines, sines = np.cos(angles), np.sin(angles)
        for layer in self.layers:
            states += _attention(states, layer, cosines, sines)
            _normalize_rows(states, layer["attn_output_norm.weight"], layer["attn_output_norm.bias"])
            states += _feed_forward(states, layer)
            _normalize_rows(states, layer["layer_output_norm.weight"], layer["layer_output_norm.bias"])
        vector = states.mean(axis=0)
        norm = np.linalg.norm(vector)
        if not np.isfinite(norm) or norm <= 0:
            raise ValueError("The embedding model returned an invalid query vector.")
        return vector / norm

