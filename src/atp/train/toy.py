from __future__ import annotations

from pathlib import Path
from typing import Any

from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizer


class ToyTokenizer(PreTrainedTokenizer):
    def __init__(self) -> None:
        tokens = ["<pad>", "<bos>", "<eos>", "<unk>"]
        charset = [chr(i) for i in range(32, 127)] + ["\n", "\t"]
        self.vocab = {token: index for index, token in enumerate(tokens + charset)}
        self.ids_to_tokens = {index: token for token, index in self.vocab.items()}
        super().__init__(bos_token="<bos>", eos_token="<eos>", unk_token="<unk>", pad_token="<pad>")

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def get_vocab(self) -> dict[str, int]:
        return dict(self.vocab)

    def _tokenize(self, text: str) -> list[str]:
        return list(text)

    def _convert_token_to_id(self, token: str) -> int:
        return self.vocab.get(token, self.vocab[self.unk_token])

    def _convert_id_to_token(self, index: int) -> str:
        return self.ids_to_tokens.get(index, self.unk_token)

    def convert_tokens_to_string(self, tokens: list[str]) -> str:
        return "".join(tokens)

    def build_inputs_with_special_tokens(self, token_ids_0: list[int], token_ids_1: list[int] | None = None) -> list[int]:
        if token_ids_1 is not None:
            return [self.bos_token_id] + token_ids_0 + token_ids_1 + [self.eos_token_id]
        return [self.bos_token_id] + token_ids_0 + [self.eos_token_id]

    def save_vocabulary(self, save_directory: str, filename_prefix: str | None = None) -> tuple[str]:
        directory = Path(save_directory)
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / f"{filename_prefix + '-' if filename_prefix else ''}toy_vocab.txt"
        with target.open("w", encoding="utf-8") as handle:
            for token, index in sorted(self.vocab.items(), key=lambda item: item[1]):
                handle.write(f"{token}\n")
        return (str(target),)


def build_toy_model(max_length: int = 256) -> tuple[GPT2LMHeadModel, ToyTokenizer]:
    tokenizer = ToyTokenizer()
    config = GPT2Config(
        vocab_size=tokenizer.vocab_size,
        n_positions=max_length,
        n_embd=64,
        n_layer=2,
        n_head=2,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    return GPT2LMHeadModel(config), tokenizer
