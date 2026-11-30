"""回退（选择新末尾）语义：页池已满也能回退、整页归还、预测一致、不污染其他分支。"""

import numpy as np
import pytest

from app.engine import BranchNotFound, EngineError, InferenceEngine
from app.model import TinyConfig
from app.paged_cache import CacheFullError


def make_engine(page_size=4, max_pages=20, seed=777):
    cfg = TinyConfig(vocab_size=32, dim=24, n_layers=2, n_heads=2,
                     mlp_hidden=32, max_pos=128, seed=seed)
    return InferenceEngine(config=cfg, page_size=page_size, max_pages=max_pages)


def full_pred(engine, tokens):
    return int(np.argmax(engine.model.forward_full(tokens)[-1]))


def test_rewind_succeeds_when_page_pool_is_full_and_reclaims_whole_pages():
    eng = make_engine(page_size=4, max_pages=3)
    eng.create_branches([1, 2, 3, 4, 5], count=1)   # 2 帧
    eng.append_tokens(1, [6, 7, 8, 9])              # 9 token -> 3 帧，页池满
    assert eng.snapshot()["cache"]["free_pages"] == 0

    result = eng.rewind_branch(1, 3)                # 回退到第 3 个 token
    assert result["branch"]["tokens"] == [1, 2, 3]
    assert result["branch"]["length"] == 3
    assert result["reclaimed_pages"] == 2
    assert result["dropped_pages"] == [1, 2]
    state = eng.snapshot()
    assert state["cache"]["used_pages"] == 1
    assert state["cache"]["free_pages"] == 2
    # 保留的首帧仍唯一持有
    assert [f for f in state["cache"]["frames"] if f["in_use"]][0]["refs"] == 1


def test_rewind_prediction_matches_from_scratch_inference():
    eng = make_engine()
    eng.create_branches([1, 2, 3, 4, 5], count=1)
    eng.append_tokens(1, [6, 7, 8, 9, 10])
    assert eng.verify_branch(1)["consistent"]

    result = eng.rewind_branch(1, 6)
    card = result["branch"]["prediction"]["next_token_id"]
    assert card == full_pred(eng, [1, 2, 3, 4, 5, 6])
    assert eng.verify_branch(1)["consistent"]
    assert result["branch"]["prediction"]["next_token_id"] == int(
        np.argmax(eng.model.forward_full([1, 2, 3, 4, 5, 6])[-1]))


def test_rewind_recomputes_selected_token_and_reuses_earlier_kv():
    # 页大小 4，序列 7：回退点 6 落在末页中间（第 2 页逻辑只剩 2 格）
    eng = make_engine(page_size=4, max_pages=10)
    eng.create_branches([2, 4, 6], count=1)
    eng.append_tokens(1, [8, 9, 10, 11])
    used_before = eng.snapshot()["cache"]["used_pages"]

    eng.rewind_branch(1, 6)
    state = eng.snapshot()
    # 6 个 token 仍在 2 帧内，整页未被截去，页池不变
    assert state["cache"]["used_pages"] == used_before
    assert state["branches"][0]["length"] == 6
    assert eng.verify_branch(1)["consistent"]

    # 从新末尾继续续写仍与从头推理一致
    eng.append_tokens(1, [20, 21])
    assert eng.verify_branch(1)["consistent"] is True
    assert eng.snapshot()["branches"][0]["tokens"] == [2, 4, 6, 8, 9, 10, 20, 21]


def test_rewind_inside_shared_partial_page_does_not_corrupt_other_branch():
    eng = make_engine(page_size=4, max_pages=10)
    eng.create_branches([1, 2, 3, 4, 5, 6], count=3)  # 末页 fill=2，三支共享
    # 分支 2 先走一步（COW），分支 3 仍共享原始末页
    eng.append_tokens(2, [9])
    original_tail = eng.snapshot()["branches"][2]["page_table"][-1]

    # 分支 1 回退到提示词中间（共享末页里逻辑只留 1 格），再追加 3 个 token
    eng.rewind_branch(1, 5)
    eng.append_tokens(1, [10, 11, 12])

    state = eng.snapshot()
    by_id = {b["branch_id"]: b for b in state["branches"]}
    # 分支 3 的页表未变，且仍能正确预测
    assert by_id[3]["page_table"][-1] == original_tail
    assert by_id[3]["tokens"] == [1, 2, 3, 4, 5, 6]
    assert eng.verify_branch(3)["consistent"] is True
    assert eng.verify_branch(1)["consistent"] is True
    assert eng.verify_branch(2)["consistent"] is True


def test_append_after_rewind_into_private_partial_page_reuses_freed_slots():
    # 页池只有 2 页且已满；末帧独占、物理上写过 4 格，回退后逻辑只剩 2 格
    eng = make_engine(page_size=4, max_pages=2)
    eng.create_branches([1, 2, 3, 4, 5], count=1)   # 2 帧，末帧 fill=1
    eng.append_tokens(1, [6, 7, 8])                 # 8 token -> 末帧写满 4
    assert eng.snapshot()["cache"]["free_pages"] == 0

    eng.rewind_branch(1, 6)                         # 逻辑 2 格，物理仍 4 格
    assert eng.snapshot()["cache"]["free_pages"] == 0
    view = eng.append_tokens(1, [20, 21])           # 正好用完回退腾出的 2 槽
    assert view["tokens"] == [1, 2, 3, 4, 5, 6, 20, 21]
    assert eng.snapshot()["cache"]["used_pages"] == 2
    assert eng.verify_branch(1)["consistent"] is True


def test_rewind_then_append_past_page_boundary_uses_reclaimed_page():
    eng = make_engine(page_size=4, max_pages=3)
    eng.create_branches([1, 2, 3, 4, 5], count=1)   # 2 帧
    eng.append_tokens(1, [6, 7, 8, 9])              # 3 帧，满
    eng.rewind_branch(1, 3)                         # 释放 2 帧，剩 1
    before = eng.snapshot()["cache"]["free_pages"]
    view = eng.append_tokens(1, [20, 21, 22, 23])   # 需要 2 帧（首帧补齐 + 新帧）
    assert view["tokens"] == [1, 2, 3, 20, 21, 22, 23]
    assert eng.snapshot()["cache"]["free_pages"] == before - 1
    assert eng.verify_branch(1)["consistent"] is True


def test_failed_append_after_rewind_keeps_rewound_state():
    eng = make_engine(page_size=4, max_pages=3)
    eng.create_branches([1, 2, 3, 4, 5], count=1)
    eng.append_tokens(1, [6, 7, 8, 9])
    eng.rewind_branch(1, 3)
    state_after_rewind = eng.snapshot()
    with pytest.raises(CacheFullError):
        eng.append_tokens(1, [1] * 12)              # 需要多帧，放不下
    state = eng.snapshot()
    assert state["cache"]["used_pages"] == state_after_rewind["cache"]["used_pages"]
    assert [f["refs"] for f in state["cache"]["frames"]] == \
        [f["refs"] for f in state_after_rewind["cache"]["frames"]]
    b = state["branches"][0]
    assert b["tokens"] == [1, 2, 3]
    assert b["length"] == 3
    assert b["last_refused"] is not None
    assert eng.verify_branch(1)["consistent"] is True


def test_rewind_validation_and_errors():
    eng = make_engine()
    eng.create_branches([1, 2, 3], count=1)
    with pytest.raises(BranchNotFound):
        eng.rewind_branch(99, 1)
    with pytest.raises(EngineError):
        eng.rewind_branch(1, 0)
    with pytest.raises(EngineError):
        eng.rewind_branch(1, 4)                     # 超出当前长度
    with pytest.raises(EngineError):
        eng.rewind_branch(1, "2")
    # 回退到当前末尾是合法的，且预测不变
    eng.rewind_branch(1, 3)
    assert eng.verify_branch(1)["consistent"] is True
