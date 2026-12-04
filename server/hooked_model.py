"""Access to the inside of a Hugging Face causal language model: read and manipulate MLP neuron activations,
residual streams, and attention weights at runtime.

Works on any decoder-only model `AutoModelForCausalLM` loads: transformer blocks and their MLP down-projections are
discovered by shape/structure rather than hardcoded names. Everything else in the server talks to the model through
this module.
"""

from __future__ import annotations

import math
import re
import threading
from dataclasses import dataclass, field

import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

ALLOWED_TEXT = re.compile(r"[ -~‘’“”—–…éèêáàâäíóôöúüñç]+")

Addition = dict[int, torch.Tensor]
"""Dense vectors to add to the residual stream, keyed by transformer block index."""


@dataclass
class NeuronEdit:
    """Sparse manipulation of specific MLP post-activation neurons (inputs to `mlp.down_proj`) at one layer."""

    indices: torch.Tensor
    delta: torch.Tensor
    mode: str = "clamped_additive"
    bounds: torch.Tensor | None = None


@dataclass
class NeuronAblation:
    """Replaces specific MLP neuron activations with a baseline value (for causal necessity checks)."""

    indices: torch.Tensor
    baseline: torch.Tensor


@dataclass
class Intervention:
    """All runtime activation manipulations applied during a forward pass."""

    residual: Addition | None = None
    neuron_edits: dict[int, NeuronEdit] = field(default_factory=dict)
    neuron_ablations: dict[int, NeuronAblation] = field(default_factory=dict)
    attention_bias: dict[int, float] | None = None

    def is_empty(self) -> bool:
        return not self.residual and not self.neuron_edits and not self.neuron_ablations and not self.attention_bias


@dataclass
class Reading:
    """What the model made of some passages: `means[i, layer]` is passage i's mean residual state after each block; `logits` are next-token logits at every passage token."""

    means: torch.Tensor
    logits: torch.Tensor


@dataclass
class MlpStats:
    """Per-neuron SwiGLU post-activation statistics across passages and layers, plus next-token distribution summaries."""

    passage_means: torch.Tensor
    token_means: torch.Tensor
    token_stds: torch.Tensor
    top_indices: torch.Tensor
    top_log_probs: torch.Tensor
    usage: torch.Tensor
    nll: float


@dataclass
class PassageEval:
    """Lightweight batched evaluation of passage predictions under an intervention."""

    kl: float | None
    usage: torch.Tensor
    nll: float


class HookedModel:
    def __init__(self, name: str, device: str | None = None, dtype: str = "bfloat16"):
        self.name = name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if self.device == "cpu" and dtype == "bfloat16":
            dtype = "float32"
        self.dtype_name = dtype
        self.torch_dtype = getattr(torch, dtype)

        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForCausalLM.from_pretrained(name, dtype=self.torch_dtype).to(self.device).eval()
        self.blocks = _blocks_of(self.model)
        self.depth = len(self.blocks)
        self.down_projs = [_down_proj_of(block) for block in self.blocks]
        self.mlp_width = self.down_projs[0].in_features
        self.down_proj_norms = [torch.linalg.vector_norm(proj.weight.detach().float(), dim=0).cpu() for proj in self.down_projs]
        self.pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.tokenizer.eos_token_id or 0

        self._lock = threading.RLock()
        self._intervention: Intervention | None = None
        self._mask: torch.Tensor | None = None
        self._captured_residual: dict[int, torch.Tensor] | None = None
        self._mlp_accumulator: dict[str, object] | None = None
        self._cache = DynamicCache()
        self._cached_ids: list[int] = []

        for layer, block in enumerate(self.blocks):
            block.register_forward_hook(self._residual_hook_for(layer))
            self.down_projs[layer].register_forward_pre_hook(self._mlp_pre_hook_for(layer))

        self.allowed, self.starts_word = self._vocabulary_masks()

    def warmup(self) -> None:
        """Runs a tiny forward pass to initialize CUDA/SDPA kernels before serving."""
        ids = self.encode("The door opened.")
        if not ids:
            ids = [self.pad_id]
        self.begin(ids, None)
        with self._lock:
            self._cache = DynamicCache()
            self._cached_ids.clear()

    def encode(self, text: str) -> list[int]:
        return self.tokenizer(text, add_special_tokens=False)["input_ids"]

    def decode(self, ids: list[int]) -> str:
        return self.tokenizer.decode(ids)

    def chat(self, system: str, user: str, begun: str = "") -> str:
        """The prompt whose reply has already begun with `begun`, for the model to carry on."""
        if not self.tokenizer.chat_template:
            return f"{system}\n{user}\n\n{begun}"
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        if not begun:
            return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        messages.append({"role": "assistant", "content": begun})
        return self.tokenizer.apply_chat_template(messages, tokenize=False, continue_final_message=True)

    def read(
        self,
        prefixes: list[str],
        passages: list[str],
        addition: Addition | None = None,
        layers: list[int] | None = None,
        intervention: Intervention | None = None,
    ) -> Reading:
        """Reads each passage after its prefix. Interventions act on passage tokens only, never prefix tokens."""
        active = _coerce_intervention(addition, intervention)
        prefix_ids = [self.encode(prefix) for prefix in prefixes]
        passage_ids = [self.encode(passage) for passage in passages]
        rows = [before + after for before, after in zip(prefix_ids, passage_ids)]
        length = max(len(row) for row in rows)
        ids = torch.tensor([[self.pad_id] * (length - len(row)) + row for row in rows], device=self.device)
        attention = torch.tensor([[0] * (length - len(row)) + [1] * len(row) for row in rows], device=self.device)
        is_passage = torch.tensor([[0] * (length - len(after)) + [1] * len(after) for after in passage_ids], device=self.device, dtype=torch.bool)

        with self._lock, torch.inference_mode():
            self._intervention = active
            self._mask = is_passage.unsqueeze(-1)
            self._captured_residual = {} if (layers is None or len(layers) > 0) else None
            try:
                output = self.model(input_ids=ids, attention_mask=attention)
                captured = self._captured_residual or {}
            finally:
                self._intervention = None
                self._mask = None
                self._captured_residual = None
            wanted = range(self.depth) if layers is None else layers
            weights = is_passage.unsqueeze(-1).to(output.logits.dtype)
            means = [(captured[layer] * weights).sum(1) / weights.sum(1) for layer in wanted]
            return Reading(means=torch.stack(means, dim=1).float() if means else torch.empty(0), logits=output.logits[is_passage].float())

    def record_mlp_stats(
        self,
        prefixes: list[str],
        passages: list[str],
        top_k: int = 256,
        batch_size: int = 8,
    ) -> MlpStats:
        """Records per-neuron MLP post-activation means and variances across all layers in memory-safe mini-batches."""
        n = len(passages)
        passage_means = torch.zeros((n, self.depth, self.mlp_width), dtype=torch.float32)
        token_sum = torch.zeros((self.depth, self.mlp_width), dtype=torch.float64)
        token_sq_sum = torch.zeros((self.depth, self.mlp_width), dtype=torch.float64)
        total_tokens = 0
        total_nll = 0.0
        nll_tokens = 0

        top_indices_chunks: list[torch.Tensor] = []
        top_log_probs_chunks: list[torch.Tensor] = []
        vocab_size = self.model.get_output_embeddings().weight.shape[0]
        usage_sum = torch.zeros(vocab_size, dtype=torch.float64)

        for start in range(0, n, batch_size):
            end = min(n, start + batch_size)
            batch_prefixes = prefixes[start:end]
            batch_passages = passages[start:end]
            prefix_ids = [self.encode(p) for p in batch_prefixes]
            passage_ids = [self.encode(p) for p in batch_passages]
            rows = [before + after for before, after in zip(prefix_ids, passage_ids)]
            length = max(len(row) for row in rows)

            ids = torch.tensor([[self.pad_id] * (length - len(row)) + row for row in rows], device=self.device)
            attention = torch.tensor([[0] * (length - len(row)) + [1] * len(row) for row in rows], device=self.device)
            is_passage = torch.tensor([[0] * (length - len(after)) + [1] * len(after) for after in passage_ids], device=self.device, dtype=torch.bool)
            batch_tokens = int(is_passage.sum().item())
            total_tokens += batch_tokens

            accumulator = {
                "mask": is_passage,
                "start": start,
                "passage_means": passage_means,
                "token_sum": token_sum,
                "token_sq_sum": token_sq_sum,
            }
            with self._lock, torch.inference_mode():
                self._mlp_accumulator = accumulator
                try:
                    logits = self.model(input_ids=ids, attention_mask=attention).logits.float()
                finally:
                    self._mlp_accumulator = None

                passage_logits = logits[is_passage]
                log_probs = torch.log_softmax(passage_logits, dim=-1)
                top = log_probs.topk(top_k, dim=-1)
                top_indices_chunks.append(top.indices.cpu())
                top_log_probs_chunks.append(top.values.cpu())
                usage_sum += log_probs.exp().sum(0).double().cpu()

                batch_nll, batch_nll_count = _teacher_forced_nll(logits, ids, is_passage)
                total_nll += batch_nll
                nll_tokens += batch_nll_count

        token_means = (token_sum / max(total_tokens, 1)).float()
        token_vars = (token_sq_sum / max(total_tokens, 1) - (token_sum / max(total_tokens, 1)) ** 2).clamp_min(1e-8)
        token_stds = token_vars.sqrt().float()
        usage = (usage_sum / max(total_tokens, 1)).float()
        return MlpStats(
            passage_means=passage_means,
            token_means=token_means,
            token_stds=token_stds,
            top_indices=torch.cat(top_indices_chunks, dim=0),
            top_log_probs=torch.cat(top_log_probs_chunks, dim=0),
            usage=usage,
            nll=total_nll / max(nll_tokens, 1),
        )

    def eval_passages(
        self,
        prefixes: list[str],
        passages: list[str],
        intervention: Intervention | None = None,
        target_indices: torch.Tensor | None = None,
        target_log_probs: torch.Tensor | None = None,
        batch_size: int = 8,
    ) -> PassageEval:
        """Evaluates KL divergence to a target distribution, vocab usage, and passage NLL under `intervention`."""
        n = len(passages)
        vocab_size = self.model.get_output_embeddings().weight.shape[0]
        usage_sum = torch.zeros(vocab_size, dtype=torch.float64)
        total_tokens = 0
        total_kl = 0.0
        total_nll = 0.0
        nll_tokens = 0
        offset = 0

        for start in range(0, n, batch_size):
            end = min(n, start + batch_size)
            prefix_ids = [self.encode(p) for p in prefixes[start:end]]
            passage_ids = [self.encode(p) for p in passages[start:end]]
            rows = [before + after for before, after in zip(prefix_ids, passage_ids)]
            length = max(len(row) for row in rows)

            ids = torch.tensor([[self.pad_id] * (length - len(row)) + row for row in rows], device=self.device)
            attention = torch.tensor([[0] * (length - len(row)) + [1] * len(row) for row in rows], device=self.device)
            is_passage = torch.tensor([[0] * (length - len(after)) + [1] * len(after) for after in passage_ids], device=self.device, dtype=torch.bool)
            batch_tokens = int(is_passage.sum().item())

            with self._lock, torch.inference_mode():
                self._intervention = intervention
                self._mask = is_passage.unsqueeze(-1)
                try:
                    logits = self.model(input_ids=ids, attention_mask=attention).logits.float()
                finally:
                    self._intervention = None
                    self._mask = None

                passage_logits = logits[is_passage]
                log_probs = torch.log_softmax(passage_logits, dim=-1)
                usage_sum += log_probs.exp().sum(0).double().cpu()

                if target_indices is not None and target_log_probs is not None:
                    t_idx = target_indices[offset : offset + batch_tokens].to(self.device)
                    t_lp = target_log_probs[offset : offset + batch_tokens].to(self.device)
                    gathered = log_probs.gather(1, t_idx)
                    total_kl += float((t_lp.exp() * (t_lp - gathered)).sum().item())

                batch_nll, batch_nll_count = _teacher_forced_nll(logits, ids, is_passage)
                total_nll += batch_nll
                nll_tokens += batch_nll_count

            offset += batch_tokens
            total_tokens += batch_tokens

        return PassageEval(
            kl=(total_kl / max(total_tokens, 1)) if target_indices is not None else None,
            usage=(usage_sum / max(total_tokens, 1)).float(),
            nll=total_nll / max(nll_tokens, 1),
        )

    def log_likelihood(
        self,
        prefix: str,
        text: str,
        addition: Addition | None = None,
        intervention: Intervention | None = None,
    ) -> tuple[torch.Tensor, list[tuple[int, int]]]:
        """The log probability of each token of `text` read after `prefix`, with the token's character span in `text`."""
        active = _coerce_intervention(addition, intervention)
        prefix_ids = self.encode(prefix)
        encoded = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        text_ids = encoded["input_ids"]
        if not text_ids:
            return torch.empty(0), []
        ids = torch.tensor([prefix_ids + text_ids], device=self.device)
        is_text = torch.tensor([[0] * len(prefix_ids) + [1] * len(text_ids)], device=self.device, dtype=torch.bool)
        with self._lock, torch.inference_mode():
            self._intervention = active
            self._mask = is_text.unsqueeze(-1)
            try:
                logits = self.model(input_ids=ids).logits[0].float()
            finally:
                self._intervention = None
                self._mask = None
            predicted = torch.log_softmax(logits[len(prefix_ids) - 1 : -1], dim=-1)
            return predicted.gather(1, ids[0, len(prefix_ids) :].unsqueeze(1)).squeeze(1).cpu(), [tuple(span) for span in encoded["offset_mapping"]]

    def attention_matrix(self, prefix: str, text: str) -> tuple[torch.Tensor | None, list[tuple[int, int]], int]:
        """Aggregated mid-to-late-layer attention weights over `prefix + text` (max-pooled across heads, averaged across layers).

        Returns `(matrix, text_offsets, prefix_len)` where `matrix` has shape `[seq_len, seq_len]` on CPU,
        or `(None, text_offsets, prefix_len)` if the model backend cannot emit attention tensors.
        """
        prefix_ids = self.encode(prefix)
        encoded = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        text_ids = encoded["input_ids"]
        offsets = [tuple(span) for span in encoded["offset_mapping"]]
        if not text_ids:
            return None, offsets, len(prefix_ids)
        ids = torch.tensor([prefix_ids + text_ids], device=self.device)

        with self._lock, torch.inference_mode():
            prev_impl = getattr(self.model.config, "_attn_implementation", None)
            try:
                if prev_impl is not None and prev_impl != "eager":
                    self.model.config._attn_implementation = "eager"
                output = self.model(input_ids=ids, output_attentions=True, use_cache=False)
                attentions = output.attentions
            except Exception:
                attentions = None
            finally:
                if prev_impl is not None:
                    self.model.config._attn_implementation = prev_impl

            if not attentions:
                return None, offsets, len(prefix_ids)

            lo = max(0, int(0.4 * len(attentions)))
            hi = max(lo + 1, int(0.85 * len(attentions)))
            selected = attentions[lo:hi]
            # Max across heads preserves specialized entity/reference heads; mean across layers stabilizes noise.
            stacked = torch.stack([layer_attn[0].float().max(dim=0).values for layer_attn in selected], dim=0)
            return stacked.mean(dim=0).cpu(), offsets, len(prefix_ids)

    def begin(self, ids: list[int], addition: Addition | None = None, intervention: Intervention | None = None) -> torch.Tensor:
        """Reads a prompt to generate from and returns the logits of its next token, reusing the longest cached prefix."""
        active = _coerce_intervention(addition, intervention)
        with self._lock:
            shared = 0
            limit = min(len(ids) - 1, len(self._cached_ids))
            while shared < limit and ids[shared] == self._cached_ids[shared]:
                shared += 1
            if not shared:
                self._cache = DynamicCache()
            elif shared < len(self._cached_ids):
                self._cache.crop(shared - len(self._cached_ids))
            del self._cached_ids[shared:]
            if shared < len(ids) - 1:
                self.advance(ids[shared:-1], None)
            return self.advance(ids[-1:], None, active)

    def advance(self, ids: list[int], addition: Addition | None = None, intervention: Intervention | None = None) -> torch.Tensor:
        """Reads `ids` after everything cached since `begin`, under `intervention`, and returns the logits of the next token."""
        active = _coerce_intervention(addition, intervention)
        with self._lock, torch.inference_mode():
            self._intervention = active
            kwargs: dict[str, object] = {
                "input_ids": torch.tensor([ids], device=self.device),
                "past_key_values": self._cache,
                "use_cache": True,
            }
            if active is not None and active.attention_bias and len(ids) == 1:
                kv_len = len(self._cached_ids) + 1
                attn_mask = torch.zeros((1, 1, 1, kv_len), device=self.device, dtype=self.torch_dtype)
                for idx, bias in active.attention_bias.items():
                    if 0 <= idx < kv_len:
                        attn_mask[0, 0, 0, idx] = bias
                kwargs["attention_mask"] = attn_mask
            try:
                output = self.model(**kwargs)
            finally:
                self._intervention = None
            self._cache = output.past_key_values
            self._cached_ids.extend(ids)
            return output.logits[0, -1].float()

    def _residual_hook_for(self, layer: int):
        def hook(_module, _inputs, output):
            vector = self._intervention.residual.get(layer) if (self._intervention and self._intervention.residual) else None
            if vector is None and self._captured_residual is None:
                return None
            hidden = output[0] if isinstance(output, tuple) else output
            if vector is not None:
                vector = vector.to(device=hidden.device, dtype=hidden.dtype)
                hidden = hidden + (vector if self._mask is None else vector * self._mask)
            if self._captured_residual is not None:
                self._captured_residual[layer] = hidden
            if vector is None:
                return None
            return (hidden, *output[1:]) if isinstance(output, tuple) else hidden

        return hook

    def _mlp_pre_hook_for(self, layer: int):
        def hook(_module, inputs):
            acc = self._mlp_accumulator
            if acc is not None:
                act = inputs[0]
                mask: torch.Tensor = acc["mask"]  # [B, T] bool
                start: int = acc["start"]
                weights = mask.unsqueeze(-1).float()
                act_f = act.float()
                denom = weights.sum(1).clamp_min(1.0)
                batch_means = ((act_f * weights).sum(1) / denom).cpu()
                acc["passage_means"][start : start + batch_means.shape[0], layer] = batch_means
                selected = act_f[mask]
                acc["token_sum"][layer] += selected.sum(0).double().cpu()
                acc["token_sq_sum"][layer] += (selected * selected).sum(0).double().cpu()
                return None

            intervention = self._intervention
            if intervention is None:
                return None
            edit = intervention.neuron_edits.get(layer)
            ablate = intervention.neuron_ablations.get(layer)
            if edit is None and ablate is None:
                return None

            act = inputs[0].clone()
            if ablate is not None:
                baseline = ablate.baseline.to(device=act.device, dtype=act.dtype)
                if self._mask is None:
                    act[..., ablate.indices] = baseline
                else:
                    act[..., ablate.indices] = torch.where(self._mask, baseline, act[..., ablate.indices])

            if edit is not None:
                delta = edit.delta.to(device=act.device, dtype=torch.float32)
                if edit.mode == "clamped_additive" and edit.bounds is not None:
                    bounds = edit.bounds.to(device=act.device, dtype=torch.float32).clamp_min(1e-6)
                    delta = bounds * torch.tanh(delta / bounds)
                delta = delta.to(act.dtype)
                if self._mask is None:
                    act[..., edit.indices] = act[..., edit.indices] + delta
                else:
                    act[..., edit.indices] = act[..., edit.indices] + delta * self._mask.to(act.dtype)

            return (act, *inputs[1:])

        return hook

    def _vocabulary_masks(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Tokens a story may use (plain single-line Latin text, no special tokens), and those that glue onto a prior word."""
        size = len(self.tokenizer)
        pieces = self.tokenizer.batch_decode([[i] for i in range(size)])
        special = set(self.tokenizer.all_special_ids)
        allowed = [i not in special and ALLOWED_TEXT.fullmatch(piece) is not None for i, piece in enumerate(pieces)]
        starts_word = [piece[:1].isalnum() for piece in pieces]
        unused = [False] * (self.model.get_output_embeddings().weight.shape[0] - size)
        return torch.tensor(allowed + unused, device=self.device), torch.tensor(starts_word + unused, device=self.device)


def _coerce_intervention(addition: Addition | None, intervention: Intervention | None) -> Intervention | None:
    if intervention is not None:
        if addition:
            merged = dict(intervention.residual or {})
            for layer, vec in addition.items():
                merged[layer] = merged[layer] + vec if layer in merged else vec
            return Intervention(
                residual=merged,
                neuron_edits=intervention.neuron_edits,
                neuron_ablations=intervention.neuron_ablations,
                attention_bias=intervention.attention_bias,
            )
        return None if intervention.is_empty() else intervention
    return Intervention(residual=addition) if addition else None


def _teacher_forced_nll(logits: torch.Tensor, ids: torch.Tensor, is_passage: torch.Tensor) -> tuple[float, int]:
    """Sum of negative log-likelihoods and token count for teacher-forced passage tokens."""
    pred_logits = logits[:, :-1, :]
    target_ids = ids[:, 1:]
    target_mask = is_passage[:, 1:]
    count = int(target_mask.sum().item())
    if count == 0:
        return 0.0, 0
    log_probs = torch.log_softmax(pred_logits[target_mask], dim=-1)
    nll = -log_probs.gather(1, target_ids[target_mask].unsqueeze(1)).sum().item()
    return float(nll), count


def _blocks_of(model: nn.Module) -> nn.ModuleList:
    """The model's stack of transformer blocks: its longest list of modules."""
    stacks = [module for module in model.modules() if isinstance(module, nn.ModuleList)]
    if not stacks:
        raise ValueError("no stack of blocks found in the model")
    return max(stacks, key=len)


def _down_proj_of(block: nn.Module) -> nn.Linear:
    """Finds a transformer block's MLP down-projection linear layer (takes SwiGLU/GeLU neuron activations -> residual stream)."""
    mlp = getattr(block, "mlp", None) or getattr(block, "feed_forward", None)
    if mlp is not None:
        for attr in ("down_proj", "c_proj", "dense_4h_to_h", "w2", "fc2"):
            candidate = getattr(mlp, attr, None)
            if isinstance(candidate, nn.Linear):
                return candidate
        linears = [m for m in mlp.modules() if isinstance(m, nn.Linear) and m.in_features > m.out_features]
        if linears:
            return linears[-1]
    linears = [m for m in block.modules() if isinstance(m, nn.Linear) and m.in_features > m.out_features]
    if not linears:
        raise ValueError(f"no MLP down-projection found in block {type(block).__name__}")
    return linears[-1]
