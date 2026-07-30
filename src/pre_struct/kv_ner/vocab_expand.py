# -*- coding: utf-8 -*-
"""
可选的词表扩展模块：

在训练开始前扫描训练文本中被 tokenizer 编码为 [UNK] 的字符/子串，
根据出现频率自动扩展 tokenizer 词表，并同步调整模型的词嵌入矩阵。

不开启（enable=False）时完全不影响原有流程。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional, Any
from collections import Counter
import logging
import random

import torch
from transformers import PreTrainedTokenizerFast, PreTrainedTokenizer, PreTrainedModel

logger = logging.getLogger(__name__)


@dataclass
class VocabExpandConfig:
    enable: bool = False
    min_freq: int = 5
    max_new_tokens: int = 500
    scan_sample_ratio: float = 1.0
    only_single_char: bool = True
    reuse_unk_embedding: bool = True
    tokenizer_save_dir: Optional[str] = None
    verbose: bool = True


def _ensure_fast_tokenizer(tokenizer: PreTrainedTokenizer) -> PreTrainedTokenizerFast:
    if isinstance(tokenizer, PreTrainedTokenizerFast):
        return tokenizer
    raise TypeError(
        "vocab_expand 目前需要 Fast tokenizer，请使用 *TokenizerFast.from_pretrained(...) 构建。"
    )


def _scan_unk_candidates(
    tokenizer: PreTrainedTokenizerFast,
    texts: List[str],
    config: VocabExpandConfig,
) -> Tuple[List[str], Counter, Dict[str, Any]]:
    unk_id = tokenizer.unk_token_id
    if unk_id is None:
        raise ValueError("当前 tokenizer 未定义 unk_token / unk_token_id")

    total_char_count = 0
    total_unk_count = 0
    counter: Counter = Counter()

    for text in texts:
        if not text:
            continue
        if config.scan_sample_ratio < 1.0 and random.random() > config.scan_sample_ratio:
            continue

        enc = tokenizer(
            text,
            add_special_tokens=False,
            return_offsets_mapping=True,
            truncation=False,
        )
        input_ids = enc["input_ids"]
        offsets = enc["offset_mapping"]
        total_char_count += sum(max(0, end - start) for start, end in offsets)

        for tid, (start, end) in zip(input_ids, offsets):
            if tid != unk_id:
                continue
            span = text[start:end].strip()
            if not span:
                continue
            total_unk_count += 1
            if config.only_single_char and len(span) != 1:
                continue
            counter[span] += 1

    candidates = [tok for tok, cnt in counter.items() if cnt >= config.min_freq]
    candidates.sort(key=lambda x: counter[x], reverse=True)
    if config.max_new_tokens > 0:
        candidates = candidates[: config.max_new_tokens]

    stats = {
        "total_char_count": total_char_count,
        "unk_count": total_unk_count,
        "unk_ratio": (total_unk_count / total_char_count) if total_char_count else 0.0,
        "raw_candidate_count": len(counter),
        "filtered_candidate_count": len(candidates),
    }
    return candidates, counter, stats


def _init_new_token_embeddings(
    tokenizer: PreTrainedTokenizerFast,
    model: PreTrainedModel,
    new_tokens: List[str],
    config: VocabExpandConfig,
) -> None:
    if not new_tokens:
        return

    embedding = model.get_input_embeddings()
    if embedding is None:
        raise ValueError("模型未暴露 input_embeddings，无法扩展")
    device = embedding.weight.device
    unk_id = tokenizer.unk_token_id

    with torch.no_grad():
        for token in new_tokens:
            token_id = tokenizer.convert_tokens_to_ids(token)
            if token_id is None or token_id < 0:
                continue
            sub_tokens = tokenizer.tokenize(token, add_special_tokens=False)
            if sub_tokens and tokenizer.unk_token not in sub_tokens:
                sub_ids = tokenizer.convert_tokens_to_ids(sub_tokens)
                sub_embeddings = embedding(torch.tensor(sub_ids, device=device))
                embedding.weight[token_id] = sub_embeddings.mean(dim=0)
            elif config.reuse_unk_embedding and unk_id is not None:
                embedding.weight[token_id] = embedding.weight[unk_id]


def maybe_expand_vocab(
    tokenizer: PreTrainedTokenizer,
    model: PreTrainedModel,
    train_texts: List[str],
    config: Optional[VocabExpandConfig] = None,
) -> Tuple[PreTrainedTokenizer, PreTrainedModel, Dict[str, Any]]:
    if config is None:
        config = VocabExpandConfig()

    info: Dict[str, Any] = {
        "num_new_tokens": 0,
        "unk_count": 0,
        "unk_ratio": 0.0,
        "new_tokens": [],
        "stats": {},
    }

    if not config.enable:
        if config.verbose:
            logger.info("[vocab_expand] disabled, skip extension.")
        return tokenizer, model, info

    fast_tokenizer = _ensure_fast_tokenizer(tokenizer)
    if config.verbose:
        logger.info("[vocab_expand] scanning training corpus for UNK tokens...")

    new_tokens, counter, stats = _scan_unk_candidates(fast_tokenizer, train_texts, config)
    info.update(
        {
            "stats": stats,
            "unk_count": stats.get("unk_count", 0),
            "unk_ratio": stats.get("unk_ratio", 0.0),
        }
    )

    if config.verbose:
        logger.info(
            "[vocab_expand] total chars=%d, unk=%d (%.6f), candidates=%d, filtered=%d",
            stats["total_char_count"],
            stats["unk_count"],
            stats["unk_ratio"],
            stats["raw_candidate_count"],
            stats["filtered_candidate_count"],
        )

    if not new_tokens:
        if config.verbose:
            logger.info("[vocab_expand] no tokens meet the criteria, skip.")
        return tokenizer, model, info

    added = fast_tokenizer.add_tokens(new_tokens)
    if config.verbose:
        logger.info(
            "[vocab_expand] added %d/%d tokens, vocab size: %d -> %d",
            added,
            len(new_tokens),
            len(tokenizer),
            len(fast_tokenizer),
        )
    if added == 0:
        return fast_tokenizer, model, info

    new_vocab_size = len(fast_tokenizer)
    model.resize_token_embeddings(new_vocab_size)
    if hasattr(model, "update_vocab_size_metadata"):
        model.update_vocab_size_metadata(new_vocab_size)
    elif hasattr(model, "config"):
        model.config.vocab_size = new_vocab_size
    _init_new_token_embeddings(fast_tokenizer, model, new_tokens, config)

    if config.tokenizer_save_dir:
        fast_tokenizer.save_pretrained(config.tokenizer_save_dir)
        if config.verbose:
            logger.info("[vocab_expand] tokenizer saved to %s", config.tokenizer_save_dir)

    info["num_new_tokens"] = added
    info["new_tokens"] = new_tokens[:added]
    return fast_tokenizer, model, info
