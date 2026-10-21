from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

DTYPES = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


def _check_replacement_shape(replacement: torch.Tensor, states: torch.Tensor) -> None:
    """Accept one vector (d,) shared by the batch, or one vector per row (B, d)."""
    allowed = {(states.shape[-1],), (states.shape[0], states.shape[-1])}
    if tuple(replacement.shape) not in allowed:
        raise ValueError(
            f"Expected vector shape in {sorted(allowed)}, got {tuple(replacement.shape)}."
        )


@dataclass(frozen=True)
class PreparedPrompt:
    rendered: str
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    placeholder_position: int
    placeholder_token_id: int
    placeholder_token: str


class InjectedLanguageModel:
    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        dtype = DTYPES[config.get("dtype", "bfloat16")]
        self.tokenizer = AutoTokenizer.from_pretrained(config["name"])
        model_class: Any = AutoModelForCausalLM
        if config["name"].startswith("google/gemma-3-"):
            from transformers import Gemma3ForCausalLM

            model_class = Gemma3ForCausalLM
        self.model = model_class.from_pretrained(
            config["name"],
            dtype=dtype,
            device_map=config.get("device_map", "auto"),
        )
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        base_model = getattr(self.model, "model", None)
        self.has_per_layer_embeddings = bool(
            base_model is not None
            and hasattr(base_model, "get_per_layer_input_embeddings")
        )
        if self.has_per_layer_embeddings and not config.get(
            "allow_per_layer_embedding_contamination", False
        ):
            raise RuntimeError(
                "This model uses Per-Layer Embeddings, so replacing only the initial "
                "lookup does not remove the placeholder token's discrete identity. "
                "Use a standard embedding-only architecture for this experiment."
            )
        self.prompt = self._prepare_prompt(
            config["prompt"], config.get("placeholder_text", "X")
        )

    @property
    def embedding_weight(self) -> torch.Tensor:
        return self.model.get_input_embeddings().weight

    @property
    def input_device(self) -> torch.device:
        return self.embedding_weight.device

    @property
    def decoder_layers(self) -> torch.nn.ModuleList:
        base_model = getattr(self.model, "model", None)
        layers = getattr(base_model, "layers", None)
        if layers is None:
            raise RuntimeError(
                "Layer patching requires a model with decoder blocks at model.layers."
            )
        return layers

    def _render_user_prompt(self, text: str) -> str:
        messages = [{"role": "user", "content": text}]
        if self.tokenizer.chat_template:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                **self.config.get("chat_template_kwargs", {}),
            )
        return text

    def _prepare_prompt(self, text: str, placeholder: str) -> PreparedPrompt:
        if text.count(placeholder) != 1:
            raise ValueError(
                f"Placeholder {placeholder!r} must occur exactly once in the prompt."
            )
        rendered = self._render_user_prompt(text)
        start = rendered.find(placeholder)
        if start < 0 or rendered.find(placeholder, start + len(placeholder)) >= 0:
            raise ValueError("Rendered chat prompt must contain one unique placeholder.")
        encoded = self.tokenizer(
            rendered,
            return_tensors="pt",
            add_special_tokens=False,
            return_offsets_mapping=True,
        )
        offsets = encoded.pop("offset_mapping")[0].tolist()
        end = start + len(placeholder)
        positions = [
            index
            for index, (token_start, token_end) in enumerate(offsets)
            if token_start <= start and token_end >= end
        ]
        if len(positions) != 1:
            touching = [
                index
                for index, (token_start, token_end) in enumerate(offsets)
                if token_start < end and token_end > start
            ]
            raise ValueError(
                "Placeholder is not represented by one token. "
                f"Overlapping token positions: {touching}"
            )
        position = positions[0]
        token_id = int(encoded["input_ids"][0, position])
        token = self.tokenizer.convert_ids_to_tokens(token_id)
        return PreparedPrompt(
            rendered=rendered,
            input_ids=encoded["input_ids"],
            attention_mask=encoded["attention_mask"],
            placeholder_position=position,
            placeholder_token_id=token_id,
            placeholder_token=token,
        )

    @contextmanager
    def _embedding_injection(self, vector: torch.Tensor) -> Iterator[None]:
        embedding = self.model.get_input_embeddings()
        position = self.prompt.placeholder_position
        expected_sequence_length = self.prompt.input_ids.shape[1]
        state = {"injected": False}

        def hook(
            _module: torch.nn.Module,
            _inputs: tuple[torch.Tensor, ...],
            output: torch.Tensor,
        ) -> torch.Tensor:
            if state["injected"]:
                return output
            if output.ndim != 3 or output.shape[1] != expected_sequence_length:
                raise RuntimeError(
                    "The first embedding call did not contain the complete prompt; "
                    "safe injection cannot be guaranteed."
                )
            replacement = vector.to(device=output.device, dtype=output.dtype)
            _check_replacement_shape(replacement, output)
            patched = output.clone()
            patched[:, position, :] = replacement
            state["injected"] = True
            return patched

        handle = embedding.register_forward_hook(hook)
        try:
            yield
            if not state["injected"]:
                raise RuntimeError("Embedding hook was never invoked.")
        finally:
            handle.remove()

    @contextmanager
    def _residual_injection(
        self,
        vector: torch.Tensor,
        layer_index: int,
        mode: str = "replace",
    ) -> Iterator[None]:
        if mode not in {"replace", "add"}:
            raise ValueError(f"Unknown injection mode {mode!r}; use 'replace' or 'add'.")
        layers = self.decoder_layers
        if not 0 <= layer_index < len(layers):
            raise ValueError(
                f"Layer index {layer_index} is outside [0, {len(layers) - 1}]."
            )
        position = self.prompt.placeholder_position
        expected_sequence_length = self.prompt.input_ids.shape[1]
        state = {"injected": False}

        def hook(
            _module: torch.nn.Module,
            inputs: tuple[torch.Tensor, ...],
        ) -> tuple[torch.Tensor, ...]:
            if state["injected"]:
                return inputs
            if not inputs or not isinstance(inputs[0], torch.Tensor):
                raise RuntimeError("Decoder block did not receive hidden states.")
            hidden_states = inputs[0]
            if (
                hidden_states.ndim != 3
                or hidden_states.shape[1] != expected_sequence_length
            ):
                raise RuntimeError(
                    "The first decoder call did not contain the complete prompt; "
                    "safe layer injection cannot be guaranteed."
                )
            replacement = vector.to(
                device=hidden_states.device, dtype=hidden_states.dtype
            )
            _check_replacement_shape(replacement, hidden_states)
            patched = hidden_states.clone()
            if mode == "add":
                patched[:, position, :] = patched[:, position, :] + replacement
            else:
                patched[:, position, :] = replacement
            state["injected"] = True
            return (patched, *inputs[1:])

        handle = layers[layer_index].register_forward_pre_hook(hook)
        try:
            yield
            if not state["injected"]:
                raise RuntimeError("Residual-stream hook was never invoked.")
        finally:
            handle.remove()

    def _generation_args(self, config: dict[str, Any]) -> dict[str, Any]:
        return {
            "max_new_tokens": int(config.get("max_new_tokens", 160)),
            "do_sample": float(config.get("temperature", 0.0)) > 0,
            "temperature": float(config.get("temperature", 0.9)),
            "top_p": float(config.get("top_p", 0.95)),
            "pad_token_id": self.tokenizer.pad_token_id
            or self.tokenizer.eos_token_id,
        }

    @torch.inference_mode()
    def describe(self, vector: torch.Tensor, seed: int, **overrides: Any) -> str:
        config = {**self.config, **overrides}
        input_ids = self.prompt.input_ids.to(self.input_device)
        attention_mask = self.prompt.attention_mask.to(self.input_device)
        set_seed(seed)
        generation_args = self._generation_args(config)
        with self._embedding_injection(vector):
            output = self.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                **generation_args,
            )
        new_tokens = output[0, input_ids.shape[1] :]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    @torch.inference_mode()
    def describe_at_layer(
        self,
        vector: torch.Tensor,
        layer_index: int,
        seed: int,
        **overrides: Any,
    ) -> str:
        config = {**self.config, **overrides}
        input_ids = self.prompt.input_ids.to(self.input_device)
        attention_mask = self.prompt.attention_mask.to(self.input_device)
        set_seed(seed)
        with self._residual_injection(vector, layer_index):
            output = self.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                **self._generation_args(config),
            )
        new_tokens = output[0, input_ids.shape[1] :]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    @torch.inference_mode()
    def describe_batch(
        self,
        vectors: torch.Tensor,
        seed: int,
        layer_index: int | None = None,
        mode: str = "replace",
        **overrides: Any,
    ) -> list[str]:
        """Generate one description per row of ``vectors`` in a single batched call.

        All rows share the same prompt, so no padding is needed. Sampling uses one RNG
        stream seeded with ``seed`` for the whole batch.
        """
        if vectors.ndim != 2:
            raise ValueError("vectors must have shape (batch, dimension).")
        config = {**self.config, **overrides}
        batch_size = vectors.shape[0]
        input_ids = self.prompt.input_ids.to(self.input_device).expand(batch_size, -1)
        attention_mask = self.prompt.attention_mask.to(self.input_device).expand(
            batch_size, -1
        )
        set_seed(seed)
        injection = (
            self._embedding_injection(vectors)
            if layer_index is None
            else self._residual_injection(vectors, layer_index, mode)
        )
        with injection:
            output = self.model.generate(
                input_ids=input_ids.contiguous(),
                attention_mask=attention_mask.contiguous(),
                **self._generation_args(config),
            )
        new_tokens = output[:, input_ids.shape[1] :]
        return [
            self.tokenizer.decode(row, skip_special_tokens=True).strip()
            for row in new_tokens
        ]

    @torch.inference_mode()
    def capture_token_states(
        self,
        prompt_text: str,
        token_text: str,
    ) -> dict[str, torch.Tensor]:
        prepared = self._prepare_prompt(prompt_text, token_text)
        states: dict[str, torch.Tensor] = {}
        handles: list[Any] = []
        expected_length = prepared.input_ids.shape[1]
        position = prepared.placeholder_position

        def embedding_hook(
            _module: torch.nn.Module,
            _inputs: tuple[torch.Tensor, ...],
            output: torch.Tensor,
        ) -> None:
            if output.ndim != 3 or output.shape[1] != expected_length:
                raise RuntimeError("Unexpected embedding output while capturing states.")
            states["embedding"] = output[0, position].detach().float().cpu()

        handles.append(
            self.model.get_input_embeddings().register_forward_hook(embedding_hook)
        )
        for layer_index, layer in enumerate(self.decoder_layers):
            def pre_hook(
                _module: torch.nn.Module,
                inputs: tuple[torch.Tensor, ...],
                *,
                index: int = layer_index,
            ) -> None:
                hidden_states = inputs[0]
                if hidden_states.ndim != 3 or hidden_states.shape[1] != expected_length:
                    raise RuntimeError(
                        "Unexpected decoder input while capturing token states."
                    )
                states[f"pre_block_{index}"] = (
                    hidden_states[0, position].detach().float().cpu()
                )

            handles.append(layer.register_forward_pre_hook(pre_hook))
        try:
            self.model(
                input_ids=prepared.input_ids.to(self.input_device),
                attention_mask=prepared.attention_mask.to(self.input_device),
                use_cache=False,
            )
        finally:
            for handle in handles:
                handle.remove()
        expected = len(self.decoder_layers) + 1
        if len(states) != expected:
            raise RuntimeError(f"Captured {len(states)} states; expected {expected}.")
        return states

    def token_embedding(self, text: str) -> torch.Tensor:
        token_id = self.token_id(text)
        return self.embedding_weight[token_id].detach().float().cpu()

    def token_id_in_prompt(self, prompt_text: str, token_text: str) -> int:
        return self._prepare_prompt(prompt_text, token_text).placeholder_token_id

    @torch.inference_mode()
    def generate_text(
        self,
        prompt: str,
        seed: int,
        temperature: float = 0.2,
        max_new_tokens: int = 320,
    ) -> str:
        rendered = self._render_user_prompt(prompt)
        encoded = self.tokenizer(
            rendered,
            return_tensors="pt",
            add_special_tokens=False,
        )
        encoded = {key: value.to(self.input_device) for key, value in encoded.items()}
        set_seed(seed)
        output = self.model.generate(
            **encoded,
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0,
            temperature=temperature,
            top_p=0.95,
            pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
        )
        new_tokens = output[0, encoded["input_ids"].shape[1] :]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    def token_id(self, text: str) -> int:
        candidates: list[list[int]] = []
        for variant in (text, f" {text}"):
            candidates.append(
                self.tokenizer.encode(variant, add_special_tokens=False)
            )
        singletons = [ids[0] for ids in candidates if len(ids) == 1]
        if not singletons:
            raise ValueError(f"{text!r} is not a single token for this tokenizer.")
        return singletons[-1]

    @torch.inference_mode()
    def validate_token_substitution(self, word: str) -> dict[str, Any]:
        placeholder = self.config.get("placeholder_text", "X")
        native_text = self.config["prompt"].replace(placeholder, word)
        rendered = self._render_user_prompt(native_text)
        native = self.tokenizer(
            rendered,
            return_tensors="pt",
            add_special_tokens=False,
        )
        reference_ids = self.prompt.input_ids
        if native["input_ids"].shape != reference_ids.shape:
            raise ValueError(
                f"Native substitution {word!r} changed the prompt token count."
            )
        differing = torch.nonzero(
            native["input_ids"][0] != reference_ids[0], as_tuple=False
        ).flatten()
        if differing.tolist() != [self.prompt.placeholder_position]:
            raise ValueError(
                f"Native substitution differs at positions {differing.tolist()}, "
                "not only at the placeholder."
            )
        native_ids = native["input_ids"].to(self.input_device)
        native_mask = native["attention_mask"].to(self.input_device)
        native_logits = self.model(
            input_ids=native_ids,
            attention_mask=native_mask,
            use_cache=False,
        ).logits[:, -1, :]

        replacement_id = int(native["input_ids"][0, self.prompt.placeholder_position])
        replacement = self.embedding_weight[replacement_id].detach()
        reference_ids = reference_ids.to(self.input_device)
        reference_mask = self.prompt.attention_mask.to(self.input_device)
        with self._embedding_injection(replacement):
            injected_logits = self.model(
                input_ids=reference_ids,
                attention_mask=reference_mask,
                use_cache=False,
            ).logits[:, -1, :]
        difference = (native_logits.float() - injected_logits.float()).abs()
        return {
            "validation_word": word,
            "validation_token_id": replacement_id,
            "substitution_max_abs_logit_difference": float(difference.max().item()),
            "substitution_mean_abs_logit_difference": float(difference.mean().item()),
        }

    def metadata(self) -> dict[str, Any]:
        return {
            "model_name": self.config["name"],
            "model_class": type(self.model).__name__,
            "tokenizer_class": type(self.tokenizer).__name__,
            "embedding_shape": list(self.embedding_weight.shape),
            "embedding_dtype": str(self.embedding_weight.dtype),
            "placeholder_position": self.prompt.placeholder_position,
            "placeholder_token_id": self.prompt.placeholder_token_id,
            "placeholder_token": self.prompt.placeholder_token,
            "rendered_prompt": self.prompt.rendered,
            "has_per_layer_embeddings": self.has_per_layer_embeddings,
            "decoder_layer_count": len(self.decoder_layers),
            "layer_patch_boundary": "pre_block residual stream",
        }
