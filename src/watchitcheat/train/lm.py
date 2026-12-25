"""Loading, sampling and scoring with an MLX language model.

Copied with small changes from the sibling project grpo-clarification-alignment (same author, MIT).
"""

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import mlx.core as mx
import mlx.nn as nn
from mlx.nn.layers.base import Module
from mlx.utils import tree_flatten, tree_unflatten
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.tuner.utils import linear_to_lora_layers

Params = dict[str, mx.array]


@dataclass(frozen=True)
class Lora:
    rank: int = 8
    scale: float = 10.0
    layers: int = 16


@dataclass(frozen=True)
class Sample:
    """One model reply: the prompt, the tokens it chose, and how likely each one was."""

    prompt: tuple[int, ...]
    tokens: tuple[int, ...]
    logprobs: tuple[float, ...] = ()


class LanguageModel:
    def __init__(self, path: Path, lora: Lora | None = None) -> None:
        # mlx-lm treats a path that does not exist as a Hugging Face name and downloads it.
        if not (path / "config.json").is_file():
            raise FileNotFoundError(f"no model in {path}")
        self.path, self.lora = path, lora
        self.model, self.tokenizer = load(str(path))[:2]
        self.model.freeze()
        if lora is not None:
            mx.random.seed(0)
            linear_to_lora_layers(
                self.model,
                min(lora.layers, len(self.model.layers)),
                {"rank": lora.rank, "scale": lora.scale, "dropout": 0.0},
            )
        self.model.train()

    # Adapter weights

    def adapter(self) -> Params:
        return dict(tree_flatten(self.model.trainable_parameters()))

    def set_adapter(self, params: Params) -> None:
        self.model.update(tree_unflatten(list(params.items())))

    def save_adapter(self, folder: Path) -> None:
        """Written in mlx-lm's own layout, so `mlx_lm.generate --adapter-path` can read it."""
        if self.lora is None:
            raise ValueError("this model has no adapter")
        folder.mkdir(parents=True, exist_ok=True)
        mx.save_safetensors(str(folder / "adapters.safetensors"), self.adapter())
        config = {
            "fine_tune_type": "lora",
            "num_layers": self.lora.layers,
            "lora_parameters": {"rank": self.lora.rank, "scale": self.lora.scale, "dropout": 0.0},
        }
        (folder / "adapter_config.json").write_text(json.dumps(config, indent=1) + "\n")

    def load_adapter(self, folder: Path) -> None:
        loaded = mx.load(str(folder / "adapters.safetensors"))
        if not isinstance(loaded, dict) or loaded.keys() != self.adapter().keys():
            raise ValueError(f"the adapter in {folder} does not fit this model")
        self.set_adapter(loaded)

    # Text and tokens

    def encode_prompt(self, messages: list[dict[str, str]]) -> tuple[int, ...]:
        return tuple(self.tokenizer.apply_chat_template(messages, add_generation_prompt=True))

    def encode_reply(self, text: str) -> tuple[int, ...]:
        ids: list[int] = self.tokenizer.encode(text, add_special_tokens=False)
        return (*ids, self.tokenizer.eos_token_id)

    def decode(self, tokens: tuple[int, ...]) -> str:
        end = self.tokenizer.eos_token_ids
        text: str = self.tokenizer.decode([t for t in tokens if t not in end])
        return text

    # Sampling and scoring

    def sample(
        self, prompt: tuple[int, ...], n: int, temperature: float, key: mx.array, limit: int = 128
    ) -> list[Sample]:
        """Draw n replies to one prompt together. Temperature 0 takes the likeliest token.

        The log-probabilities kept are those of the untempered model, because that is the
        distribution the update differentiates.
        """
        cache = make_prompt_cache(self.model)
        self.model(mx.array([prompt[:-1]]), cache=cache)
        for layer in cache:
            # The prompt is read once and its memory is then shared out to every reply.
            layer.keys = mx.repeat(layer.keys, n, axis=0)
            layer.values = mx.repeat(layer.values, n, axis=0)
        mx.eval([(layer.keys, layer.values) for layer in cache])
        last, ended = mx.array([prompt[-1:]] * n), mx.zeros(n, dtype=mx.bool_)
        ends = mx.array(sorted(self.tokenizer.eos_token_ids))
        chosen: list[mx.array] = []
        scores: list[mx.array] = []
        for _ in range(limit):
            logits = self.model(last, cache=cache)[:, -1, :].astype(mx.float32)
            logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
            if temperature == 0:
                token = mx.argmax(logits, axis=-1)
            else:
                key, use = mx.random.split(key)
                token = mx.random.categorical(logits / temperature, key=use)
            chosen.append(token)
            scores.append(mx.take_along_axis(logprobs, token[:, None], axis=-1)[:, 0])
            ended = ended | (token[:, None] == ends[None]).any(axis=-1)
            mx.eval(token, scores[-1], ended)
            if ended.all().item():
                break
            last = token[:, None]
        tokens: Any = mx.stack(chosen, axis=1).tolist()
        values: Any = mx.stack(scores, axis=1).tolist()
        stops = self.tokenizer.eos_token_ids
        out = []
        for row, score in zip(tokens, values, strict=True):
            length = next((i + 1 for i, t in enumerate(row) if t in stops), len(row))
            out.append(Sample(prompt, tuple(row[:length]), tuple(score[:length])))
        return out


@dataclass(frozen=True)
class Batch:
    """Prompts with their replies, right-padded, and where in each row the reply sits."""

    ids: mx.array  # rows by tokens
    positions: mx.array  # rows by reply length: the position that predicts each reply token
    targets: mx.array
    mask: mx.array

    def pad(self, values: list[tuple[float, ...]]) -> mx.array:
        """Give stored per-token values the same shape as the reply."""
        width = self.mask.shape[1]
        return mx.array([[*v, *[0.0] * (width - len(v))] for v in values], dtype=mx.float32)


def collate(samples: list[Sample]) -> Batch:
    width = max(len(s.prompt) + len(s.tokens) for s in samples)
    longest = max(len(s.tokens) for s in samples)
    ids, positions, targets, mask = [], [], [], []
    for s in samples:
        full = [*s.prompt, *s.tokens]
        ids.append(full + [0] * (width - len(full)))
        spare = longest - len(s.tokens)
        first = len(s.prompt) - 1
        positions.append([*range(first, first + len(s.tokens)), *[0] * spare])
        targets.append([*s.tokens, *[0] * spare])
        mask.append([1.0] * len(s.tokens) + [0.0] * spare)
    return Batch(mx.array(ids), mx.array(positions), mx.array(targets), mx.array(mask))


def token_logprobs(model: Module, batch: Batch) -> mx.array:
    """Log-probability of every reply token, with zeros in the padding.

    Scores over the vocabulary are computed only where the reply is. Doing it for the whole
    prompt would need gigabytes and throw nearly all of it away.
    """
    network: Any = model
    hidden = network.model(batch.ids)
    hidden = mx.take_along_axis(hidden, batch.positions[:, :, None], axis=1)
    return _score(network, hidden, batch.targets, batch.mask)


def shared_logprobs(model: Module, prompt: tuple[int, ...], replies: Batch) -> mx.array:
    """The same numbers and gradients as `token_logprobs`, for many replies to one prompt.

    The prompt is read once, not once per reply. A group of eight then costs about one long
    pass instead of eight. `replies` is a batch collated with only the last prompt token.
    """
    network: Any = model
    cache = make_prompt_cache(model)
    network.model(mx.array([prompt[:-1]]), cache=cache)
    n = replies.ids.shape[0]
    for layer in cache:
        used = layer.offset
        layer.keys = mx.repeat(layer.keys[..., :used, :], n, axis=0)
        layer.values = mx.repeat(layer.values[..., :used, :], n, axis=0)
    # MLX's vector attention kernel (q_len <= 4 with a KV cache) skips logsumexp and fails on VJP.
    inp = replies.ids[:, :-1]
    q_len = inp.shape[1]
    if q_len < 8:
        pad = mx.zeros((n, 8 - q_len), dtype=inp.dtype)
        hidden = network.model(mx.concatenate([inp, pad], axis=1), cache=cache)[:, :q_len, :]
    else:
        hidden = network.model(inp, cache=cache)
    return _score(network, hidden, replies.targets, replies.mask)


def _score(network: Any, hidden: mx.array, targets: mx.array, mask: mx.array) -> mx.array:
    if network.args.tie_word_embeddings:
        logits = network.model.embed_tokens.as_linear(hidden)
    else:
        logits = network.lm_head(hidden)
    return -nn.losses.cross_entropy(logits.astype(mx.float32), targets) * mask
