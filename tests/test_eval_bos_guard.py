"""Regression tests for leading `<bos>` enforcement and `chat_model_turn` offline evals."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from bench.bench_v2_matrix_accuracy import (  # noqa: E402
    _score_hiddens_exact,
    build_chat_model_turn_ids,
    build_parser,
    prepare_eval_samples,
    resolve_eval_mode,
    validate_teacher_cache_metadata,
)
from eval.gate1_ppl_kl import encode_text_with_bos, ensure_bos_token_ids  # noqa: E402


class _FakeTokenizer:
    def __init__(
        self,
        bos_token_id: int | None,
        *,
        emits_bos: bool = False,
        chat_template: str | None = None,
        close_thought_in_template: bool = True,
        vocab: dict[str, int] | None = None,
    ) -> None:
        self.bos_token_id = bos_token_id
        self._emits_bos = emits_bos
        self.chat_template = chat_template
        self._close_thought_in_template = close_thought_in_template
        self._vocab = vocab or {}
        self.rendered_prompts: list[str] = []

    def get_vocab(self) -> dict[str, int]:
        return dict(self._vocab)

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
    ) -> str:
        assert tokenize is False
        assert add_generation_prompt is True
        user_text = messages[0]["content"]
        if self._close_thought_in_template:
            out = (
                f"<bos><|turn>user\n{user_text}<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"
            )
        else:
            out = f"<bos><|turn>user\n{user_text}<turn|>\n<|turn>model\n"
        self.rendered_prompts.append(out)
        return out

    def __call__(self, text: str, **kwargs: Any) -> dict[str, list[int]]:
        add_special = bool(kwargs.get("add_special_tokens", True))
        parts = text.split()
        base: list[int] = []
        for idx, tok in enumerate(parts):
            if tok.startswith("<bos>") and self.bos_token_id is not None:
                base.append(self.bos_token_id)
                rem = tok[len("<bos>") :]
                if rem:
                    base.append(200 + idx)
            elif tok == "<|channel>thought":
                base.append(901)
            elif tok == "<channel|>":
                base.append(902)
            else:
                base.append(100 + idx)
        if add_special and self._emits_bos and self.bos_token_id is not None:
            base = [self.bos_token_id, *base]
        max_len = kwargs.get("max_length")
        if max_len is not None:
            base = base[: int(max_len)]
        return {"input_ids": base}


def test_gemma4_missing_bos_is_prepended_once_and_respects_max_length() -> None:
    """Gemma 4 defines bos_token_id=2 but post_processor omits <bos> on raw encode."""
    tok = _FakeTokenizer(bos_token_id=2, emits_bos=False)
    assert encode_text_with_bos(tok, "Hello world") == [2, 100, 101]
    assert encode_text_with_bos(tok, "a b c d e", max_length=4) == [2, 100, 101, 102]


def test_existing_bos_is_never_double_prepended() -> None:
    tok = _FakeTokenizer(bos_token_id=2, emits_bos=True)
    assert encode_text_with_bos(tok, "Hello world") == [2, 100, 101]
    assert ensure_bos_token_ids([2, 100, 101], tok) == [2, 100, 101]


def test_qwen_without_bos_token_id_stays_untouched() -> None:
    tok = _FakeTokenizer(bos_token_id=None, emits_bos=False)
    assert encode_text_with_bos(tok, "Hello world") == [100, 101]
    assert encode_text_with_bos(tok, "a b c d", max_length=3) == [100, 101, 102]


def test_resolve_eval_mode_auto_and_overrides() -> None:
    gemma4_tok = _FakeTokenizer(
        bos_token_id=2,
        chat_template="{{ bos_token }}<|turn>user\n...<|channel>thought\n<channel|>",
    )
    gemma2_tok = _FakeTokenizer(
        bos_token_id=2,
        chat_template="<start_of_turn>user\n{{ content }}<end_of_turn>",
    )
    qwen_tok = _FakeTokenizer(
        bos_token_id=None,
        chat_template="<|im_start|>user\n{{ content }}<|im_end|>",
    )
    base_tok = _FakeTokenizer(bos_token_id=2, chat_template=None)

    assert resolve_eval_mode("auto", gemma4_tok, model_key="gemma4-26b") == "chat_model_turn"
    assert resolve_eval_mode("auto", gemma4_tok, model_key=None) == "chat_model_turn"
    assert resolve_eval_mode("auto", gemma2_tok, model_key=None) == "chat_model_turn"
    assert resolve_eval_mode("auto", qwen_tok, model_key="qwen35-4b") == "raw"
    assert resolve_eval_mode("auto", qwen_tok, model_key="qwen4-35b") == "raw"
    assert resolve_eval_mode("auto", qwen_tok, model_key="gemma4-26b") == "chat_model_turn"
    assert resolve_eval_mode("auto", base_tok, model_key="gemma4-26b") == "raw"
    assert resolve_eval_mode("raw", gemma4_tok, model_key="gemma4-26b") == "raw"
    assert (
        resolve_eval_mode("chat_model_turn", qwen_tok, model_key="qwen35-4b") == "chat_model_turn"
    )
    with pytest.raises(ValueError, match="Unsupported eval_mode"):
        resolve_eval_mode("bogus", gemma4_tok)


def test_build_chat_model_turn_ids_single_bos_thought_closure_and_truncation() -> None:
    # 1. Template already closes thought block; tokenizer emits extra BOS that must be deduped.
    tok_closed = _FakeTokenizer(
        bos_token_id=2,
        emits_bos=True,
        chat_template="<|turn>user\n...<|channel>thought\n<channel|>",
        close_thought_in_template=True,
    )
    ids, score_start = build_chat_model_turn_ids(
        tok_closed, "alpha beta gamma", domain="python_code", max_length=64
    )
    assert ids[0] == 2
    assert ids[1] != 2
    assert score_start > 1
    assert ids[score_start:] == [100, 101, 102]
    assert len(ids) == score_start + 3

    # 2. Template ends with <|turn>model\n without closed thought block -> appends empty thought.
    tok_open = _FakeTokenizer(
        bos_token_id=2,
        emits_bos=False,
        chat_template="<|turn>user\n...<|turn>model\n<|channel>thought",
        close_thought_in_template=False,
    )
    ids_open, start_open = build_chat_model_turn_ids(tok_open, "alpha beta", max_length=64)
    assert ids_open[0] == 2
    assert 901 in ids_open[:start_open]
    assert 902 in ids_open[:start_open]
    assert ids_open[start_open:] == [100, 101]

    # 3. Vocab fallback when chat_template doesn't literally contain <|channel>thought.
    tok_vocab = _FakeTokenizer(
        bos_token_id=2,
        emits_bos=False,
        chat_template="<|turn>user\n...<|turn>model\n",
        close_thought_in_template=False,
        vocab={"<|channel>thought": 901},
    )
    ids_v, start_v = build_chat_model_turn_ids(tok_vocab, "one", max_length=64)
    assert 901 in ids_v[:start_v] and 902 in ids_v[:start_v]
    assert ids_v[start_v:] == [100]

    # 4. Tiny max_length guard keeps at least 1 scored body token without raising.
    ids_tiny, start_tiny = build_chat_model_turn_ids(tok_closed, "a b c", max_length=4)
    assert len(ids_tiny) == 4
    assert start_tiny == 3
    assert ids_tiny[start_tiny:] == [100]


def test_prepare_eval_samples_and_cli_eval_mode_flag() -> None:
    samples = [
        {"domain": "python_code", "text": "def f(): return 1"},
        {"domain": "tech_zh", "text": "a b c"},
    ]
    gemma_tok = _FakeTokenizer(
        bos_token_id=2,
        chat_template="<|turn>user\n...<|channel>thought\n<channel|>",
    )
    qwen_tok = _FakeTokenizer(
        bos_token_id=None,
        chat_template="<|im_start|>user\n<|im_end|>",
    )

    g_ids, g_starts, g_mode = prepare_eval_samples(
        gemma_tok, samples, max_length=128, eval_mode="auto", model_key="gemma4-26b"
    )
    assert g_mode == "chat_model_turn"
    assert len(g_ids) == 2 and all(s > 1 for s in g_starts)
    assert all(seq[0] == 2 for seq in g_ids)

    q_ids, q_starts, q_mode = prepare_eval_samples(
        qwen_tok, samples, max_length=128, eval_mode="auto", model_key="qwen35-4b"
    )
    assert q_mode == "raw"
    assert q_starts == [1, 1]
    assert q_ids[0] == encode_text_with_bos(qwen_tok, samples[0]["text"], max_length=128)

    args = build_parser().parse_args(
        [
            "--model",
            "gemma4-26b",
            "--format",
            "bf16",
            "--model-dir",
            "/tmp/m",
            "--out-json",
            "/tmp/o.json",
            "--eval-mode",
            "chat_model_turn",
        ]
    )
    assert args.eval_mode == "chat_model_turn"


def test_validate_teacher_cache_metadata_fail_closed() -> None:
    good = {
        "eval_mode": "chat_model_turn",
        "corpus_sha256": "abc123",
        "score_starts": [21, 20],
    }
    validate_teacher_cache_metadata(
        good,
        resolved_eval_mode="chat_model_turn",
        corpus_sha="abc123",
        score_starts=[21, 20],
    )

    with pytest.raises(ValueError, match="eval_mode mismatch"):
        validate_teacher_cache_metadata(
            {"corpus_sha256": "abc123", "score_starts": [21, 20]},
            resolved_eval_mode="chat_model_turn",
            corpus_sha="abc123",
            score_starts=[21, 20],
        )

    with pytest.raises(ValueError, match="eval_mode mismatch"):
        validate_teacher_cache_metadata(
            {**good, "eval_mode": "raw"},
            resolved_eval_mode="chat_model_turn",
            corpus_sha="abc123",
            score_starts=[21, 20],
        )

    with pytest.raises(ValueError, match="corpus_sha256 mismatch"):
        validate_teacher_cache_metadata(
            good,
            resolved_eval_mode="chat_model_turn",
            corpus_sha="different",
            score_starts=[21, 20],
        )

    with pytest.raises(ValueError, match="score_starts mismatch"):
        validate_teacher_cache_metadata(
            good,
            resolved_eval_mode="chat_model_turn",
            corpus_sha="abc123",
            score_starts=[1, 1],
        )


def test_score_hiddens_exact_masks_prefix_tokens_only(tmp_path: Path) -> None:
    """Verify pred_offset = score_start - 1 scores exact response tokens and ignores prefix."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")

    # Minimal local config.json so AutoConfig loads without network.
    cfg = {
        "model_type": "llama",
        "hidden_size": 4,
        "vocab_size": 4,
        "num_hidden_layers": 1,
        "num_attention_heads": 1,
        "intermediate_size": 8,
    }
    (tmp_path / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    # Sequence of length 6: prefix indices 0..2 (score_start=3), response indices 3..5.
    # Identity lm_head: logit[v] = hidden[v].
    w_eye = torch.eye(4, dtype=torch.bfloat16)
    ids = torch.tensor([[0, 1, 2, 3, 2, 1]], dtype=torch.long)

    # Teacher hidden states: predict next token strongly everywhere.
    t_h = torch.zeros((6, 4), dtype=torch.bfloat16)
    # Prefix positions 0,1 predict tokens 1,2; prefix end pos 2 predicts response token 3;
    # response pos 3 predicts token 2; response pos 4 predicts token 1.
    for pos, next_tok in ((0, 1), (1, 2), (2, 3), (3, 2), (4, 1)):
        t_h[pos, next_tok] = 10.0

    # Student matches teacher 100% on response predictions (pos 2,3,4),
    # but is totally wrong on prefix predictions (pos 0,1)!
    s_h = t_h.clone()
    s_h[0] = torch.tensor([10.0, -10.0, 0.0, 0.0], dtype=torch.bfloat16)
    s_h[1] = torch.tensor([10.0, 0.0, -10.0, 0.0], dtype=torch.bfloat16)

    samples = [{"domain": "python_code", "text": "dummy"}]
    masked = _score_hiddens_exact(
        "nvfp4",
        [s_h],
        [t_h],
        samples,
        [ids],
        bf16_dir=tmp_path,
        model_dir=tmp_path,
        device_str="cpu",
        cached_w_teacher=w_eye,
        score_starts=[3],
    )
    # Must score ONLY the 3 response tokens (ids[3]=3, ids[4]=2, ids[5]=1), with 0 KL & 100% Top-1!
    assert masked["eval_tokens"] == 3
    assert math.isclose(masked["kl_mean"], 0.0, abs_tol=1e-6)
    assert masked["top1_match_pct"] == 100.0
    assert masked["ppl"] < 1.01

    # Unmasked (score_starts=None -> default 1) includes prefix errors at pos 0,1.
    unmasked = _score_hiddens_exact(
        "nvfp4",
        [s_h],
        [t_h],
        samples,
        [ids],
        bf16_dir=tmp_path,
        model_dir=tmp_path,
        device_str="cpu",
        cached_w_teacher=w_eye,
    )
    assert unmasked["eval_tokens"] == 5
    assert unmasked["kl_mean"] > 1.0
    assert unmasked["top1_match_pct"] == 60.0
