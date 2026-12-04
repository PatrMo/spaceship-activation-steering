"""The steering engine: continues a story while future knobs manipulate specific MLP neurons and attention boxes
bias attention logits directly inside the model — never written into a prompt.

Also provides activation-native endpoints for Focus Monitor (`/influence`), Keyword Relevance (`/relevance`),
Attention Boxes (`/attention`), and Realization (`/realize`), all computed directly from the same hooked model.
"""

from __future__ import annotations

import math
import re
import threading
from typing import Callable, Iterator

import torch

from catalog import CATALOG
from hooked_model import HookedModel, Intervention
from identify import STORY_REQUEST, STORY_SYSTEM, VectorBank
from neurons import FULL_STRENGTH as NEURON_FULL_STRENGTH
from neurons import NeuronBank, unit_and_amount

MENU_SIZE = 5
MIN_NEW_TOKENS = 120
MAX_NEW_TOKENS = 200
TEMPERATURE = 0.8
TOP_P = 0.92
REPETITION_PENALTY = 1.15
REPETITION_WINDOW = 160
SENTENCE_END = re.compile(r"[.!?…][\"'”’)\]]*$")
WORD_RE = re.compile(r"[^\W_]+(?:['’][^\W_]+)*")
MAX_REALIZE_CHARS = 4000
MAX_ATTENTION_CHARS = 3600
PROBE_STRENGTH = 1.0
REALIZED_GAIN = 0.08
REALIZED_SHARPNESS = 25.0
RESIDUAL_FULL_STRENGTH = 4.0
LEAD_PHRASE_BIAS = 0.75
LEAD_KEYWORD_BIAS = 1.65

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "did", "do", "for", "from", "had", "has", "have",
    "he", "her", "hers", "him", "his", "i", "if", "in", "into", "is", "it", "its", "me", "my", "no", "not", "of", "on",
    "one", "or", "out", "she", "so", "than", "that", "the", "their", "them", "then", "there", "they", "this", "to",
    "up", "was", "we", "were", "what", "when", "where", "which", "who", "with", "would", "you", "your",
}


class Engine:
    def __init__(
        self,
        model: HookedModel,
        neuron_bank: NeuronBank | None = None,
        vector_bank: VectorBank | None = None,
        gain: float = 1.0,
        mode: str = "neuron",
        manipulation: str = "orthogonalized",
    ):
        self.model = model
        self.neuron_bank = neuron_bank
        self.vector_bank = vector_bank
        self.gain = gain
        self.mode = mode
        self.manipulation = manipulation

        self.turn = threading.Lock()
        self._epoch_lock = threading.Lock()
        self.epoch = 0
        self._complete_waiting = 0

    def health(self) -> dict:
        return {
            "model": self.model.name,
            "device": self.model.device,
            "dtype": self.model.dtype_name,
            "blocks": self.model.depth,
            "mlp_width": self.model.mlp_width,
            "mode": self.mode,
            "manipulation": self.manipulation,
            "gain": self.gain,
            "loaded_dimensions": len(self.neuron_bank.identified) if self.mode == "neuron" and self.neuron_bank else len(self.vector_bank.identified) if self.vector_bank else 0,
        }

    def vectors(self) -> list[dict]:
        """Backwards-compatible vector/neuron summary list."""
        if self.mode == "neuron" and self.neuron_bank is not None:
            return self.neuron_bank.report()
        return self.vector_bank.report() if self.vector_bank is not None else []

    def neurons(self) -> dict:
        """Detailed neuron bank inspection payload for `GET /neurons`."""
        return {
            "model": self.model.name,
            "mode": self.mode,
            "manipulation": self.manipulation,
            "blocks": self.model.depth,
            "mlp_width": self.model.mlp_width,
            "dimensions": self.neuron_bank.report() if self.neuron_bank is not None else [],
        }

    def dimensions(self, taken: list[dict]) -> list[dict]:
        """The menu a new knob offers: the catalog's dimensions not yet taken."""
        taken_names = {dimension["name"].lower() for dimension in taken}
        return [entry["dimension"] for entry in CATALOG if entry["dimension"]["name"] not in taken_names][:MENU_SIZE]

    def prepare(self, dimensions: list[dict]) -> None:
        """Pre-identifies or loads dimensions ahead of their first use."""
        for dimension in dimensions:
            if self.mode == "neuron" and self.neuron_bank is not None:
                self.neuron_bank.identify(dimension)
            elif self.vector_bank is not None:
                self.vector_bank.identify(dimension)

    def bump_epoch(self) -> int:
        """Immediately invalidates any in-flight `/complete` stream before acquiring GPU locks."""
        with self._epoch_lock:
            self.epoch += 1
            return self.epoch

    def complete(
        self,
        prefix: str,
        leads: list[dict],
        controls: list[dict],
        epoch: int | None = None,
        is_cancelled: Callable[[], bool] | None = None,
    ) -> Iterator[str]:
        """Streams text continuing `prefix`, steered by neuron hooks (`controls`) and attention-bias hooks (`leads`)."""
        if epoch is None:
            epoch = self.bump_epoch()

        def stopped() -> bool:
            return epoch != self.epoch or (is_cancelled is not None and is_cancelled())

        prefix_trimmed = prefix.rstrip()
        full_prompt = self.model.chat(STORY_SYSTEM, STORY_REQUEST, prefix_trimmed)
        ids = self.model.encode(full_prompt)
        attention_bias = self._attention_bias_for(full_prompt, prefix_trimmed, leads)
        intervention = self._intervention(controls, attention_bias=attention_bias)

        with self._epoch_lock:
            self._complete_waiting += 1
        try:
            with self.turn:
                if stopped():
                    return
                logits = self.model.begin(ids, intervention=intervention)
        finally:
            with self._epoch_lock:
                self._complete_waiting -= 1

        generated: list[int] = []
        emitted = 0
        is_mid_word = prefix[-1:].isalnum()
        while True:
            if stopped():
                return
            token = self._sample(logits, ids, generated, must_start_word=not generated and is_mid_word)
            generated.append(token)
            text = self.model.decode(generated)
            if prefix[-1:].isspace():
                text = text.lstrip()
            if len(text) > emitted:
                yield text[emitted:]
                emitted = len(text)
            is_sentence_end = SENTENCE_END.search(text.rstrip()) is not None
            if len(generated) >= MAX_NEW_TOKENS or (len(generated) >= MIN_NEW_TOKENS and is_sentence_end):
                return
            with self.turn:
                if stopped():
                    return
                logits = self.model.advance([token], intervention=intervention)

    def realize(self, context: str, sentences: list[str], asked: list[int], control: dict) -> list[dict]:
        """Scores each asked sentence by the log-likelihood gained under the control's own neuron/vector hook."""
        if not asked:
            return []
        text = context.strip()[-MAX_REALIZE_CHARS:]
        spans = []
        for sentence in sentences[: max(asked) + 1]:
            start = len(text) + (1 if text else 0)
            text = f"{text} {sentence}" if text else sentence
            spans.append((start, len(text)))

        prefix = self.model.chat(STORY_SYSTEM, STORY_REQUEST)
        full_strength = NEURON_FULL_STRENGTH if self.mode == "neuron" else RESIDUAL_FULL_STRENGTH
        probe = self._intervention([{**control, "strength": PROBE_STRENGTH / full_strength}], toward_pole=True)

        with self.turn:
            plain, offsets = self.model.log_likelihood(prefix, text)
        with self.turn:
            pushed, _ = self.model.log_likelihood(prefix, text, intervention=probe)

        gained = pushed - plain
        results = []
        for index in asked:
            start, end = spans[index]
            tokens = [i for i, (token_start, token_end) in enumerate(offsets) if token_end > start and token_start < end]
            if tokens:
                gain = float(gained[tokens].mean())
                results.append({"index": index, "confidence": 1.0 / (1.0 + math.exp(-REALIZED_SHARPNESS * (gain - REALIZED_GAIN)))})
        return results

    def attention_boxes(self, text: str, max_boxes: int = 3) -> list[dict]:
        """Identifies 1–3 key phrases driving the next token directly from the model's mid-to-late-layer attention weights."""
        if not text.strip():
            return []
        words = [(m.start(), m.end(), m.group(0)) for m in WORD_RE.finditer(text)]
        if not words:
            return []

        window_start = max(0, len(text) - MAX_ATTENTION_CHARS)
        snippet = text[window_start:]
        prefix = self.model.chat(STORY_SYSTEM, STORY_REQUEST)
        with self.turn:
            matrix, offsets, prefix_len = self.model.attention_matrix(prefix, snippet)
        if matrix is None or not offsets:
            return []

        # Last token's attention over snippet tokens.
        tip_row = matrix[-1, prefix_len : prefix_len + len(offsets)]
        word_scores: list[tuple[int, float]] = []
        for w_idx, (w_start, w_end, raw) in enumerate(words):
            if w_end <= window_start:
                continue
            rel_start = w_start - window_start
            rel_end = w_end - window_start
            toks = [i for i, (ts, te) in enumerate(offsets) if te > rel_start and ts < rel_end]
            if not toks:
                continue
            score = float(tip_row[toks].sum().item())
            if raw.lower() in STOPWORDS or len(raw) <= 2:
                score *= 0.15
            # Slight recency balance so the very last token does not monopolize every box.
            if w_idx >= len(words) - 2:
                score *= 0.65
            word_scores.append((w_idx, score))

        word_scores.sort(key=lambda item: item[1], reverse=True)
        score_by_idx = dict(word_scores)
        boxes: list[dict] = []
        taken_centers: list[int] = []
        for center, score in word_scores:
            if score <= 0:
                break
            if any(abs(center - other) < 4 for other in taken_centers):
                continue
            before = 0
            while before < 2 and center - before - 1 >= 0 and score_by_idx.get(center - before - 1, 0.0) >= score * 0.2:
                before += 1
            after = 0
            while after < 2 and center + after + 1 < len(words) and score_by_idx.get(center + after + 1, 0.0) >= score * 0.2:
                after += 1
            if before == 0 and after == 0:
                if center > 0:
                    before = 1
                if center + 1 < len(words):
                    after = 1
            boxes.append({"keyword": center, "before": before, "after": after})
            taken_centers.append(center)
            if len(boxes) >= max_boxes:
                break
        return boxes

    def influence(self, sentences: list[str], focus: dict) -> list[dict]:
        """Scores how strongly each sentence connects to `focus` using real cross-span attention weights."""
        if not sentences:
            return []
        text = ""
        spans: list[tuple[int, int]] = []
        for sentence in sentences:
            start = len(text) + (1 if text else 0)
            text = f"{text} {sentence}" if text else sentence
            spans.append((start, len(text)))

        focus_text = focus.get("text", "").strip()
        if focus.get("kind") == "next sentence":
            focus_start = len(text) + (1 if text else 0)
            combined = f"{text} {focus_text}" if text else focus_text
            focus_span = (focus_start, len(combined))
        else:
            combined = text
            pos = combined.rfind(focus_text)
            if pos == -1:
                pos = combined.lower().rfind(focus_text.lower())
            if pos == -1:
                return [{"index": i, "strength": 0.0} for i in range(len(sentences))]
            focus_span = (pos, pos + len(focus_text))

        prefix = self.model.chat(STORY_SYSTEM, STORY_REQUEST)
        with self.turn:
            matrix, offsets, prefix_len = self.model.attention_matrix(prefix, combined[-MAX_ATTENTION_CHARS:])
        if matrix is None or not offsets:
            return [{"index": i, "strength": 0.0} for i in range(len(sentences))]

        trim = max(0, len(combined) - MAX_ATTENTION_CHARS)
        focus_toks = _tokens_in_span(offsets, focus_span[0] - trim, focus_span[1] - trim, prefix_len)
        if not focus_toks:
            return [{"index": i, "strength": 0.0} for i in range(len(sentences))]

        raw_scores: list[float] = []
        for s_start, s_end in spans:
            sent_toks = _tokens_in_span(offsets, s_start - trim, s_end - trim, prefix_len)
            if not sent_toks:
                raw_scores.append(0.0)
                continue
            # Symmetric attention mass between focus and sentence (handles both causal directions for hovered boxes).
            forward = matrix[focus_toks][:, sent_toks].sum().item()
            backward = matrix[sent_toks][:, focus_toks].sum().item()
            mass = (forward + backward) / math.sqrt(max(len(sent_toks) * len(focus_toks), 1))
            raw_scores.append(float(mass))

        return [{"index": i, "strength": score} for i, score in enumerate(_normalize_unit(raw_scores))]

    def relevance(self, story: str, tip: str, leads: list[dict]) -> list[dict]:
        """Scores how relevant each attention box's keyword is to `tip` from live attention weights."""
        if not leads or not tip.strip():
            return []
        story_trimmed = story.strip()
        tip_trimmed = tip.strip()
        combined = f"{story_trimmed} {tip_trimmed}".strip()
        trim = max(0, len(combined) - MAX_ATTENTION_CHARS)
        snippet = combined[trim:]
        tip_start = len(combined) - len(tip_trimmed) - trim
        tip_end = len(snippet)

        prefix = self.model.chat(STORY_SYSTEM, STORY_REQUEST)
        with self.turn:
            matrix, offsets, prefix_len = self.model.attention_matrix(prefix, snippet)
        if matrix is None or not offsets:
            return [{"index": i, "relevance": 0.0} for i in range(len(leads))]

        tip_toks = _tokens_in_span(offsets, tip_start, tip_end, prefix_len)
        if not tip_toks:
            return [{"index": i, "relevance": 0.0} for i in range(len(leads))]

        # Baseline mean attention per story token so scores reflect genuine lift over uniform attention.
        story_toks = _tokens_in_span(offsets, 0, max(0, tip_start - 1), prefix_len)
        baseline = float(matrix[tip_toks][:, story_toks].mean().item()) if story_toks else 1e-4
        baseline = max(baseline, 1e-5)

        results: list[dict] = []
        for idx, lead in enumerate(leads):
            phrase = f"{lead.get('before', '')}{lead.get('keyword', '')}{lead.get('after', '')}"
            kw = lead.get("keyword", "")
            pos = snippet[:tip_start].rfind(phrase)
            if pos == -1:
                pos = snippet[:tip_start].lower().rfind(phrase.lower())
            if pos != -1:
                kw_start = pos + len(lead.get("before", ""))
                kw_end = kw_start + len(kw)
                lead_toks = _tokens_in_span(offsets, kw_start, kw_end, prefix_len) or _tokens_in_span(offsets, pos, pos + len(phrase), prefix_len)
            else:
                lead_toks = []
            if not lead_toks:
                results.append({"index": idx, "relevance": 0.0})
                continue
            attn = float(matrix[tip_toks][:, lead_toks].mean().item())
            ratio = attn / baseline
            score = 1.0 - math.exp(-0.55 * max(0.0, ratio - 0.5))
            results.append({"index": idx, "relevance": round(max(0.0, min(1.0, score)), 3)})
        return results

    def _attention_bias_for(self, full_prompt: str, prefix_trimmed: str, leads: list[dict]) -> dict[int, float] | None:
        """Maps attention-box `leads` onto exact token positions in `full_prompt` for direct attention-logit biasing."""
        if not leads or not prefix_trimmed:
            return None
        prefix_offset = full_prompt.rfind(prefix_trimmed)
        if prefix_offset == -1:
            return None
        encoded = self.model.tokenizer(full_prompt, add_special_tokens=False, return_offsets_mapping=True)
        offsets = [tuple(span) for span in encoded["offset_mapping"]]
        biases: dict[int, float] = {}
        for lead in leads:
            before = lead.get("before", "")
            keyword = lead.get("keyword", "")
            after = lead.get("after", "")
            phrase = f"{before}{keyword}{after}"
            if not phrase.strip():
                continue
            rel_pos = prefix_trimmed.rfind(phrase)
            if rel_pos == -1:
                rel_pos = prefix_trimmed.lower().rfind(phrase.lower())
            if rel_pos == -1:
                continue
            pos = prefix_offset + rel_pos
            phrase_end = pos + len(phrase)
            kw_start = pos + len(before)
            kw_end = kw_start + len(keyword)
            for tok_idx, (ts, te) in enumerate(offsets):
                if te <= pos or ts >= phrase_end:
                    continue
                is_kw = te > kw_start and ts < kw_end
                bias = LEAD_KEYWORD_BIAS if is_kw else LEAD_PHRASE_BIAS
                biases[tok_idx] = max(biases.get(tok_idx, 0.0), bias)
        return biases or None

    def _intervention(
        self,
        controls: list[dict],
        toward_pole: bool = False,
        attention_bias: dict[int, float] | None = None,
    ) -> Intervention | None:
        if self.mode == "neuron" and self.neuron_bank is not None:
            return self.neuron_bank.compose_intervention(
                controls,
                gain=self.gain,
                manipulation=self.manipulation,
                toward_pole=toward_pole,
                attention_bias=attention_bias,
            )
        residual: dict[int, torch.Tensor] = {}
        if self.vector_bank is not None:
            for control in controls:
                identified = self.vector_bank.identify(control["dimension"])
                unit, amount = unit_and_amount(control, toward_pole)
                if abs(amount) < 1e-3:
                    continue
                vector = identified.vectors[unit].to(self.model.device) * (amount * identified.scales[unit] * RESIDUAL_FULL_STRENGTH * self.gain)
                residual[identified.layer] = residual.get(identified.layer, 0) + vector
        intervention = Intervention(residual=residual or None, attention_bias=attention_bias or None)
        return None if intervention.is_empty() else intervention

    def _sample(self, logits: torch.Tensor, prompt: list[int], generated: list[int], must_start_word: bool) -> int:
        logits = logits.clone()
        recent = torch.tensor((prompt + generated)[-REPETITION_WINDOW:], device=logits.device).unique()
        seen = logits[recent]
        logits[recent] = torch.where(seen > 0, seen / REPETITION_PENALTY, seen * REPETITION_PENALTY)
        logits[~self.model.allowed] = -math.inf
        if must_start_word:
            logits[self.model.starts_word] = -math.inf
        ordered, order = torch.softmax(logits / TEMPERATURE, dim=-1).sort(descending=True)
        ordered[ordered.cumsum(0) - ordered > TOP_P] = 0
        return int(order[torch.multinomial(ordered, 1)])


def _tokens_in_span(offsets: list[tuple[int, int]], start: int, end: int, prefix_len: int) -> list[int]:
    if end <= start:
        return []
    return [prefix_len + i for i, (ts, te) in enumerate(offsets) if te > start and ts < end]


def _normalize_unit(values: list[float]) -> list[float]:
    if not values:
        return []
    hi = max(values)
    lo = min(values)
    if hi <= 1e-8 or hi - lo <= 1e-8:
        return [0.0 for _ in values]
    return [round((v - lo) / (hi - lo), 3) for v in values]
