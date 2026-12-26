"""Decoder LLM model runner implementation (STAGE3_PLAN §3.1)."""

import logging
from typing import Any, ClassVar

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from models.base import FormattedInput, Model, ModelSpec, Precision, Prediction
from models.device import select_device

logger = logging.getLogger(__name__)


def span_token_indices(offsets: list[tuple[int, int]], lo: int, hi: int) -> list[int]:
    """Indices of tokens whose character range overlaps [lo, hi) (special tokens have empty ranges and are skipped)."""
    return [n for n, (a, b) in enumerate(offsets) if b > a and a < hi and b > lo]


class DecoderRunner(Model):
    """Low-level transformers runner for instruction-tuned decoder models."""

    # Extra arguments for the tokenizer's chat template, e.g. {"enable_thinking": False} for models that otherwise write
    # a reasoning block before the answer (Qwen3.5, Gemma 4; plan v3 D3, 2026-12-07). Templates ignore unknown keys.
    CHAT_TEMPLATE_KWARGS: ClassVar[dict[str, Any]] = {}

    id: str
    device: torch.device
    _spec: ModelSpec
    _precision: Precision
    _fallback_template: str | None
    _system_role_supported: bool
    _tokenizer: Any
    _model: Any

    def __init__(
        self,
        spec: ModelSpec,
        *,
        precision: Precision | None = None,
        fallback_template: str | None = None,
    ) -> None:
        self._spec = spec
        self.id = spec.name
        self.device = select_device()
        self._fallback_template = fallback_template

        # Resolve precision: config > spec.default_precision, then cpu-force-fp32
        resolved_precision = precision if precision is not None else spec.default_precision
        if self.device.type == "cpu":
            if resolved_precision != "fp32":
                logger.warning(
                    f"Forcing precision to fp32 on CPU (requested: {resolved_precision})"
                )
                resolved_precision = "fp32"
        elif self.device.type == "mps" and resolved_precision == "bf16":
            try:
                # Test MPS bf16 compatibility
                torch.tensor([], dtype=torch.bfloat16, device="mps")
            except Exception:
                logger.warning("MPS does not support bf16 on this system. Falling back to fp32.")
                resolved_precision = "fp32"

        self._precision = resolved_precision

        dtype_map = {
            "fp32": torch.float32,
            "fp16": torch.float16,
            "bf16": torch.bfloat16,
        }
        torch_dtype = dtype_map[self._precision]

        # Explicit flushed prints (not tqdm) so there's always visible progress in
        # non-tty environments (e.g. Colab `!` cells), where HF's own download bars
        # can render invisibly for the whole download and this is the only feedback
        # until it's done - this step can take a long time on a first, cold run.
        print(f"Loading tokenizer for {spec.hf_repo}@{spec.revision}...", flush=True)
        self._tokenizer = AutoTokenizer.from_pretrained(
            spec.hf_repo,
            revision=spec.revision,
            padding_side="left",
        )
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token
        print("Tokenizer loaded.", flush=True)

        print(
            f"Loading model {spec.hf_repo}@{spec.revision} "
            f"(dtype={torch_dtype}, device={self.device})... "
            "this downloads the weights on a first/cold run and can take a while",
            flush=True,
        )
        self._model = AutoModelForCausalLM.from_pretrained(
            spec.hf_repo,
            revision=spec.revision,
            dtype=torch_dtype,
        )
        self._model.to(self.device)
        self._model.eval()
        print(f"Model loaded and moved to {self.device}.", flush=True)

        # Some chat templates (e.g. Gemma-2) reject a "system" message outright with
        # a jinja2 TemplateError - probe once at load time and fold system into the
        # user turn for those templates instead of failing every predict() call.
        self._system_role_supported = True
        if self._tokenizer.chat_template:
            try:
                self._tokenizer.apply_chat_template(
                    [{"role": "system", "content": "x"}, {"role": "user", "content": "y"}],
                    tokenize=False,
                    add_generation_prompt=True,
                    **self.CHAT_TEMPLATE_KWARGS,
                )
            except Exception:
                self._system_role_supported = False

    def _build_prompt(self, fi: FormattedInput) -> str:
        messages = fi.meta.get("messages", [])
        system_content = ""
        user_content = ""
        for msg in messages:
            if msg["role"] == "system":
                system_content = msg["content"]
            elif msg["role"] == "user":
                user_content = msg["content"]

        if not self._tokenizer.chat_template:
            if not self._fallback_template:
                raise ValueError(
                    f"Tokenizer for {self.id} has no chat template and no fallback template was provided."
                )
            return self._fallback_template.format(system=system_content, user=user_content)

        if system_content and not self._system_role_supported:
            chat_messages = [{"role": "user", "content": f"{system_content}\n\n{user_content}"}]
        else:
            chat_messages = messages
        prompt = self._tokenizer.apply_chat_template(
            chat_messages,
            tokenize=False,
            add_generation_prompt=True,
            **self.CHAT_TEMPLATE_KWARGS,
        )
        if not isinstance(prompt, str):
            raise TypeError("Expected apply_chat_template to return a string")
        return prompt

    def score_options(
        self, batch: list[FormattedInput], options: list[list[str]], chunk: int = 8
    ) -> list[list[float]]:
        """Sum of log-probabilities of each option text as the continuation of the item's prompt (plan v3, outcome
        `p_gold`): the same prompt as `predict`, teacher-forced, no generation. One list of scores per item."""
        rows: list[
            tuple[int, list[int], int]
        ] = []  # (item index, full token ids, number of option tokens)
        for n, (fi, opts) in enumerate(zip(batch, options, strict=True)):
            prompt = self._build_prompt(fi)
            p_ids = self._tokenizer(prompt)["input_ids"]
            for o in opts:
                f_ids = self._tokenizer(prompt + o)["input_ids"]
                k = max(1, len(f_ids) - len(p_ids))
                rows.append((n, list(f_ids), k))
        scores: list[list[float]] = [[] for _ in batch]
        pad = int(self._tokenizer.pad_token_id)
        for start in range(0, len(rows), chunk):
            part = rows[start : start + chunk]
            width = max(len(r[1]) for r in part)
            ids = torch.tensor(
                [[pad] * (width - len(r[1])) + r[1] for r in part], device=self.device
            )
            mask = torch.tensor(
                [[0] * (width - len(r[1])) + [1] * len(r[1]) for r in part], device=self.device
            )
            with torch.no_grad():
                logp = torch.log_softmax(
                    self._model(input_ids=ids, attention_mask=mask).logits.float(), dim=-1
                )
            for j, (n, _, k) in enumerate(part):
                target = ids[j, width - k :]
                pred = logp[
                    j, width - k - 1 : width - 1
                ]  # logits at t predict token t + 1 (left padding)
                scores[n].append(float(pred.gather(1, target.unsqueeze(1)).sum()))
        return scores

    def prompt_text(self, fi: FormattedInput) -> str:
        """The exact prompt string `predict` feeds the model (chat template applied)."""
        return self._build_prompt(fi)

    def residual_at(self, text: str, lo: int, hi: int) -> torch.Tensor | None:
        """Residual stream of every layer [layers + 1, hidden] at the last token overlapping characters [lo, hi) of
        `text` (fed as is, no template added). None if no token overlaps the span or the tokenizer has no offsets."""
        try:
            enc = self._tokenizer(text, return_tensors="pt", return_offsets_mapping=True)
        except NotImplementedError:
            return None
        offsets = [tuple(o) for o in enc.pop("offset_mapping")[0].tolist()]
        idx = span_token_indices(offsets, lo, hi)
        if not idx:
            return None
        enc = {k: v.to(self.device) for k, v in enc.items()}
        with torch.no_grad():
            out = self._model(**enc, output_hidden_states=True)
        return torch.stack([h[0, idx[-1]] for h in out.hidden_states]).float().cpu()

    def residuals_span_and_last(
        self, text: str, lo: int, hi: int
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """One forward pass over `text` (fed as is): the residual stream of every layer [layers + 1, hidden] at the
        last token overlapping characters [lo, hi), and at the last token of `text` (where the answer is generated
        from). None if no token overlaps the span or the tokenizer has no offsets."""
        try:
            enc = self._tokenizer(text, return_tensors="pt", return_offsets_mapping=True)
        except NotImplementedError:
            return None
        offsets = [tuple(o) for o in enc.pop("offset_mapping")[0].tolist()]
        idx = span_token_indices(offsets, lo, hi)
        if not idx:
            return None
        enc = {k: v.to(self.device) for k, v in enc.items()}
        with torch.no_grad():
            out = self._model(**enc, output_hidden_states=True)
        span = torch.stack([h[0, idx[-1]] for h in out.hidden_states]).float().cpu()
        last = torch.stack([h[0, -1] for h in out.hidden_states]).float().cpu()
        return span, last

    def attention_from_last(self, text: str) -> tuple[torch.Tensor, list[tuple[int, int]]] | None:
        """Attention weights from the last token of `text` (fed as is; where the answer is produced) to every token,
        averaged over heads, for every layer: [layers, seq], plus the tokens' character offsets. Switches the model to
        eager attention on first use (the default kernels do not return attention weights). Plan O64."""
        try:
            enc = self._tokenizer(text, return_tensors="pt", return_offsets_mapping=True)
        except NotImplementedError:
            return None
        offsets = [(int(a), int(b)) for a, b in enc.pop("offset_mapping")[0].tolist()]
        if not getattr(self, "_eager_attention", False):
            self._model.set_attn_implementation("eager")
            self._eager_attention = True
        enc = {k: v.to(self.device) for k, v in enc.items()}
        with torch.no_grad():
            out = self._model(**enc, output_attentions=True)
        rows = [a[0, :, -1, :].float().mean(dim=0) for a in out.attentions]
        return torch.stack(rows).cpu(), offsets

    def attention_matrix(self, text: str) -> tuple[torch.Tensor, list[tuple[int, int]]] | None:
        """Full attention of `text` (fed as is), averaged over heads, for every layer: [layers, seq, seq] (row = query
        token, column = attended token), plus the tokens' character offsets. Eager attention, as `attention_from_last`.
        Used for the lookback measure of Ghosh et al. (ICLR 2027, eq. 4; plan O64, design amendment 2)."""
        try:
            enc = self._tokenizer(text, return_tensors="pt", return_offsets_mapping=True)
        except NotImplementedError:
            return None
        offsets = [(int(a), int(b)) for a, b in enc.pop("offset_mapping")[0].tolist()]
        if not getattr(self, "_eager_attention", False):
            self._model.set_attn_implementation("eager")
            self._eager_attention = True
        enc = {k: v.to(self.device) for k, v in enc.items()}
        with torch.no_grad():
            out = self._model(**enc, output_attentions=True)
        return torch.stack([a[0].float().mean(dim=0) for a in out.attentions]).cpu(), offsets

    def decoder_layers(self) -> Any:
        """The model's list of decoder blocks (nested differently in multimodal checkpoints such as Gemma 3/4)."""
        n = int(getattr(self._model.config, "num_hidden_layers", 0) or 0)
        if not n:
            n = int(
                getattr(getattr(self._model.config, "text_config", None), "num_hidden_layers", 0)
                or 0
            )
        cands = [
            (name, mod)
            for name, mod in self._model.named_modules()
            if name.endswith("layers")
            and isinstance(mod, torch.nn.ModuleList)
            and (not n or len(mod) == n)
        ]
        best = min(cands, key=lambda c: len(c[0])) if cands else None
        if best is None:
            raise RuntimeError(f"{self.id}: decoder layers not found")
        return best[1]

    def _steer_hook(self, layer: int, position: int, delta: torch.Tensor) -> Any:
        """Forward hook adding `delta` to the residual stream output of block `layer` at token `position` (IdioSteer
        §4.3: one position, one layer; the output of decoder block `layer`, i.e. hidden_states[layer + 1])."""

        def hook(_mod: Any, _inp: Any, out: Any) -> Any:
            h = out[0] if isinstance(out, tuple) else out
            if h.shape[1] > position:
                h[:, position, :] += delta.to(h.dtype).to(h.device)
            return out

        return self.decoder_layers()[layer].register_forward_hook(hook)

    def _span_position(self, text: str, lo: int, hi: int) -> tuple[list[int], int] | None:
        enc = self._tokenizer(text, return_offsets_mapping=True)
        idx = span_token_indices([tuple(o) for o in enc["offset_mapping"]], lo, hi)
        return (list(enc["input_ids"]), idx[-1]) if idx else None

    def residual_at_steered(
        self, text: str, lo: int, hi: int, layer: int, delta: torch.Tensor | None
    ) -> torch.Tensor | None:
        """Residual stream of every layer at the last token of span [lo, hi) of `text`, with `delta` added at that
        token after decoder block `layer` (None = no push). Used to calibrate the push strength."""
        got = self._span_position(text, lo, hi)
        if got is None:
            return None
        ids, pos = got
        handle = self._steer_hook(layer, pos, delta) if delta is not None else None
        try:
            with torch.no_grad():
                out = self._model(
                    input_ids=torch.tensor([ids], device=self.device), output_hidden_states=True
                )
        finally:
            if handle is not None:
                handle.remove()
        return torch.stack([h[0, pos] for h in out.hidden_states]).float().cpu()

    def score_options_steered(
        self,
        fi: FormattedInput,
        options: list[str],
        span_in_text: tuple[str, int, int],
        layer: int,
        delta: torch.Tensor | None,
    ) -> list[float] | None:
        """One push (or none): see `score_options_steered_multi`."""
        got = self.score_options_steered_multi(fi, options, span_in_text, layer, [delta])
        return None if got is None else got[0]

    def score_options_steered_multi(
        self,
        fi: FormattedInput,
        options: list[str],
        span_in_text: tuple[str, int, int],
        layer: int,
        deltas: list[torch.Tensor | None],
        chunk_rows: int = 12,
    ) -> list[list[float]] | None:
        """Sum of log-probabilities of each option as the continuation of the item's prompt (as `score_options`),
        once per push in `deltas` (None = no push), each added after decoder block `layer` at the last token of a
        character span. `span_in_text` = (text that appears verbatim in the prompt, lo, hi). All pushes for one prompt
        run batched (one row per push and option, `chunk_rows` rows per forward pass); rows are right-padded, so the
        pushed position is the same token in every row. None if the span cannot be located."""
        text, lo, hi = span_in_text
        prompt = self._build_prompt(fi)
        start = prompt.find(text)
        if start < 0:
            return None
        got = self._span_position(prompt, start + lo, start + hi)
        if got is None:
            return None
        p_ids, pos = got
        opt_rows: list[tuple[list[int], int]] = []
        for o in options:
            f_ids = list(self._tokenizer(prompt + o)["input_ids"])
            if f_ids[: len(p_ids)] != p_ids:
                return None  # prompt tokens changed when the option was appended
            opt_rows.append((f_ids, len(f_ids) - len(p_ids)))
        rows = [(d, o) for d in range(len(deltas)) for o in range(len(options))]
        flat: list[float] = []
        pad = int(self._tokenizer.pad_token_id)
        for c in range(0, len(rows), chunk_rows):
            part = rows[c : c + chunk_rows]
            seqs = [opt_rows[o][0] for _, o in part]
            width = max(len(q) for q in seqs)
            ids = torch.tensor([q + [pad] * (width - len(q)) for q in seqs], device=self.device)
            mask = torch.tensor(
                [[1] * len(q) + [0] * (width - len(q)) for q in seqs], device=self.device
            )
            ds = [deltas[d] for d, _ in part]
            handle = None
            if any(x is not None for x in ds):
                ref = next(x for x in ds if x is not None)
                mat = torch.stack([x if x is not None else torch.zeros_like(ref) for x in ds])
                handle = self._steer_hook(layer, pos, mat)
            try:
                with torch.no_grad():
                    logits = self._model(input_ids=ids, attention_mask=mask).logits
            finally:
                if handle is not None:
                    handle.remove()
            for j, (_, o) in enumerate(part):
                f_ids, k = opt_rows[o]
                n = len(f_ids)
                lp = torch.log_softmax(logits[j, n - k - 1 : n - 1].float(), dim=-1)
                flat.append(float(lp.gather(1, ids[j, n - k : n].unsqueeze(1)).sum()))
        return [flat[d * len(options) : (d + 1) * len(options)] for d in range(len(deltas))]

    def hidden_states(
        self, fi: FormattedInput, text: str, span: tuple[int, int] | None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Interpretability pilot (plan v3 F1): the residual stream of every layer for the item's prompt (the same
        prompt as `predict`), one item, no padding. Returns (last prompt token [layers + 1, hidden],
        mean over the tokens of `span` [layers + 1, hidden] or None). `span` is a character span inside `text`, and
        `text` must appear verbatim in the prompt; otherwise the span result is None."""
        prompt = self._build_prompt(fi)
        try:
            enc = self._tokenizer(prompt, return_tensors="pt", return_offsets_mapping=True)
            offsets = [tuple(o) for o in enc.pop("offset_mapping")[0].tolist()]
        except NotImplementedError:  # slow tokenizers have no offsets: last token only
            enc = self._tokenizer(prompt, return_tensors="pt")
            offsets, span = [], None
        enc = {k: v.to(self.device) for k, v in enc.items()}
        with torch.no_grad():
            out = self._model(**enc, output_hidden_states=True)
        states = (
            torch.stack([h[0] for h in out.hidden_states]).float().cpu()
        )  # [layers + 1, tokens, hidden]
        pooled = None
        start = prompt.find(text) if span is not None else -1
        if span is not None and start >= 0:
            idx = span_token_indices(offsets, start + span[0], start + span[1])
            if idx:
                pooled = states[:, idx, :].mean(dim=1)
        return states[:, -1, :], pooled

    def predict(self, batch: list[FormattedInput]) -> list[Prediction]:
        if not batch:
            return []

        prompts = [self._build_prompt(fi) for fi in batch]

        # Retrieve generation kwargs from the first item
        gen_kwargs = batch[0].meta.get("generate_kwargs", {})
        temperature = float(gen_kwargs.get("temperature", 0.0))
        max_new_tokens = int(gen_kwargs.get("max_new_tokens", 32))
        do_sample = bool(gen_kwargs.get("do_sample", False))

        kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "pad_token_id": self._tokenizer.pad_token_id,
            "eos_token_id": self._tokenizer.eos_token_id,
        }
        if do_sample and temperature > 0.0:
            kwargs["temperature"] = temperature

        inputs = self._tokenizer(prompts, padding=True, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self._model.generate(**inputs, **kwargs)

        predictions: list[Prediction] = []
        for i, fi in enumerate(batch):
            input_len = inputs["input_ids"][i].shape[0]
            output_tokens = outputs[i][input_len:]
            raw_text = self._tokenizer.decode(output_tokens, skip_special_tokens=True).strip()
            predictions.append(
                Prediction(
                    id=fi.id,
                    raw=raw_text,
                    parsed=None,
                    meta={},
                )
            )

        return predictions
