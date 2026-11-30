"""定长页分页 KV 缓存。

物理内存被切成固定数量、固定槽位数的 *帧（frame，即物理页）*，由帧池统一管理：

* 每个分支持有一张 *页表*：逻辑页 -> 物理帧 id 的映射；
* 多个分支的页表可指向同一物理帧，帧上带引用计数，实现初始前缀共享；
* 未填满的末页也只有一份物理副本；
* 向共享的未满末页追加时触发 *写时复制（COW）*：先复制出私有帧再写入，
  其他分支看到的旧帧保持不变；
* 整页（已填满）被共享时无需复制——追加只会写入新分配的帧。

每个分支还可以持有比物理帧 ``fill`` 更短的 *逻辑 KV 长度*（rewind 之后出现）：
``gather`` / ``append`` 都接受 ``kv_len`` 参数，只读写该长度以内的槽位，
共享帧的物理内容因此不会被某个分支的回退破坏。
``truncate`` 丢弃逻辑长度之后整页，引用计数归零的帧立即回到空闲池。

缓存本身不做加锁，由上层引擎串行化访问。
"""

from __future__ import annotations

import math

import numpy as np


class CacheFullError(RuntimeError):
    """剩余物理帧不足以容纳本次操作。"""

    def __init__(self, required: int, available: int):
        super().__init__(
            f"缓存页数不足：本次需要 {required} 个空闲页，当前仅剩 {available} 个")
        self.required = required
        self.available = available


class PagedKVCache:
    def __init__(self, n_layers: int, n_heads: int, head_dim: int,
                 page_size: int, max_pages: int):
        if page_size <= 0 or max_pages <= 0:
            raise ValueError("page_size 和 max_pages 必须为正整数")
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.page_size = page_size
        self.max_pages = max_pages

        # 物理帧内按层独立存储，层维度不可省略，否则各层 KV 会互相覆盖
        shape = (max_pages, n_layers, page_size, n_heads, head_dim)
        self.k_store = np.zeros(shape, dtype=np.float32)
        self.v_store = np.zeros(shape, dtype=np.float32)
        # 每帧当前已写入的槽位数（仅对页表末帧可能 < page_size）
        self.fill = np.zeros(max_pages, dtype=np.int64)
        # 物理帧引用计数：被多少张页表引用
        self.refs = np.zeros(max_pages, dtype=np.int64)
        self._free = list(range(max_pages))
        self._free.reverse()  # pop() 时从 id=0 开始分配，便于观察

    # ------------------------------------------------------------------ #
    # 帧池基础操作
    # ------------------------------------------------------------------ #
    @property
    def used_pages(self) -> int:
        return self.max_pages - len(self._free)

    @property
    def free_pages(self) -> int:
        return len(self._free)

    def _alloc_frame(self) -> int:
        if not self._free:
            raise CacheFullError(1, 0)
        fid = self._free.pop()
        self.fill[fid] = 0
        self.refs[fid] = 1
        return fid

    def _release_frame(self, fid: int) -> None:
        self.refs[fid] -= 1
        if self.refs[fid] < 0:
            raise AssertionError(f"帧 {fid} 引用计数变为负数")
        if self.refs[fid] == 0:
            self.fill[fid] = 0
            self._free.append(fid)

    # ------------------------------------------------------------------ #
    # 页表操作
    # ------------------------------------------------------------------ #
    def fork(self, page_table):
        """复制页表（共享全部物理帧），新页表的帧引用计数加一。"""
        for fid in page_table:
            self.refs[fid] += 1
        return list(page_table)

    def release(self, page_table) -> None:
        """放弃一张页表：只回收引用计数归零（无人再用）的帧。"""
        for fid in page_table:
            self._release_frame(fid)

    def allocate_prefill(self, kv_per_layer):
        """为 prefill 产生的 KV 分配帧并拷贝数据。

        kv_per_layer: 每层 (K, V)，形状均为 (T, H, Dh)。
        返回新页表。所有分支的同一段提示词由引擎保证只调用一次、再 fork 共享。
        """
        t = kv_per_layer[0][0].shape[0]
        if t <= 0:
            raise ValueError("prefill KV 为空")
        n_frames = math.ceil(t / self.page_size)
        if n_frames > self.free_pages:
            raise CacheFullError(n_frames, self.free_pages)

        table: list[int] = []
        written = 0
        while written < t:
            fid = self._alloc_frame()
            table.append(fid)
            take = min(self.page_size, t - written)
            sl = slice(written, written + take)
            for layer, (lk, lv) in enumerate(kv_per_layer):
                self.k_store[fid, layer, :take, :, :] = lk[sl]
                self.v_store[fid, layer, :take, :, :] = lv[sl]
            self.fill[fid] = take
            written += take
        return table

    def _append_requirements(self, page_table, n_tokens, kv_len=None):
        """计算追加 n 个 token 需要的额外空闲帧数，以及是否触发 COW。

        ``kv_len`` 为分支当前的逻辑 KV 长度；省略时视为整页表都已写满
        （即 ``sum(fill)``），与旧的调用方式兼容。
        """
        if n_tokens == 0:
            return 0, False
        if not page_table:
            return math.ceil(n_tokens / self.page_size), False

        if kv_len is None:
            last_fill = int(self.fill[page_table[-1]])
        else:
            last_fill = kv_len - (len(page_table) - 1) * self.page_size
        last = page_table[-1]
        shared = self.refs[last] > 1
        cow = shared and last_fill < self.page_size
        need = 1 if cow else 0

        room = self.page_size - last_fill
        overflow = max(0, n_tokens - room)
        need += math.ceil(overflow / self.page_size)
        return need, cow

    def can_append(self, page_table, n_tokens: int, kv_len=None) -> bool:
        need, _ = self._append_requirements(page_table, n_tokens, kv_len)
        return need <= self.free_pages

    def append(self, page_table, new_kv_per_layer, kv_len=None):
        """向分支页表追加 n 个新 token 的 KV（原地修改页表）。

        ``kv_len`` 是追加前分支的逻辑 KV 长度（rewind 后可能短于物理填充度）。
        空间不足时抛 CacheFullError，且不改动任何现有状态（容量先于写入检查）。
        """
        n = new_kv_per_layer[0][0].shape[0]
        if n == 0:
            return page_table
        if kv_len is None:
            kv_len = sum(int(self.fill[fid]) for fid in page_table)
        need, cow = self._append_requirements(page_table, n, kv_len)
        if need > self.free_pages:
            raise CacheFullError(need, self.free_pages)

        if cow:
            old = page_table[-1]
            new = self._alloc_frame()
            # 只复制逻辑保留的槽位；回退点之后可能残留旧数据，不能一并带走
            logical_fill = kv_len - (len(page_table) - 1) * self.page_size
            self.k_store[new, :, :logical_fill] = self.k_store[old, :, :logical_fill]
            self.v_store[new, :, :logical_fill] = self.v_store[old, :, :logical_fill]
            self.fill[new] = logical_fill
            page_table[-1] = new
            self._release_frame(old)  # 旧帧若无其他引用则回收
        elif not page_table:
            # 防御性分支：空页表追加时先分配首帧（正常路径由 prefill 保证非空）
            page_table.append(self._alloc_frame())

        # 写入从逻辑长度处开始，即使末帧物理上更满也覆盖这些槽位
        written = 0
        pos = kv_len
        while written < n:
            idx = pos // self.page_size
            base = pos % self.page_size
            if idx >= len(page_table):
                page_table.append(self._alloc_frame())
            last = page_table[idx]
            take = min(self.page_size - base, n - written)
            sl_in = slice(written, written + take)
            for layer, (nk, nv) in enumerate(new_kv_per_layer):
                self.k_store[last, layer, base:base + take] = nk[sl_in]
                self.v_store[last, layer, base:base + take] = nv[sl_in]
            self.fill[last] = max(int(self.fill[last]), base + take)
            pos += take
            written += take
        return page_table

    def truncate(self, page_table, kv_len: int) -> list[int]:
        """把页表截断到逻辑长度 ``kv_len``，返回被丢弃的整页帧 id 列表。

        * ``kv_len`` 必须落在页表覆盖范围内；
        * 丢弃 ``kv_len`` 之后的所有整页，逐个释放引用，无人引用的帧回到空闲池；
        * 保留页（含部分填充的末页）的物理内容不动——其他分支可能仍共享它，
          该分支之后读写都会受 ``kv_len`` 约束，因此不会读到多余槽位。
        """
        if kv_len < 0:
            raise ValueError("kv_len 不能为负数")
        keep_pages = (kv_len + self.page_size - 1) // self.page_size
        capacity = len(page_table) * self.page_size
        if kv_len > capacity:
            raise ValueError(
                f"kv_len={kv_len} 超出页表容量 {capacity}")
        dropped = page_table[keep_pages:]
        del page_table[keep_pages:]
        for fid in dropped:
            self._release_frame(fid)
        return dropped

    def gather(self, page_table, kv_len=None):
        """按页表逻辑顺序拼出每层完整的 (K, V)，用于增量注意力计算。

        ``kv_len`` 为分支的逻辑 KV 长度；省略则使用全部已填满的槽位。
        """
        if kv_len is None:
            kv_len = sum(int(self.fill[fid]) for fid in page_table)
        remaining = kv_len
        k_parts = [[] for _ in range(self.n_layers)]
        v_parts = [[] for _ in range(self.n_layers)]
        for fid in page_table:
            if remaining <= 0:
                break
            f = min(int(self.fill[fid]), remaining)
            remaining -= f
            for layer in range(self.n_layers):
                k_parts[layer].append(self.k_store[fid, layer, :f])
                v_parts[layer].append(self.v_store[fid, layer, :f])
        return [
            (np.concatenate(k_parts[layer], axis=0) if k_parts[layer]
             else np.zeros((0, self.n_heads, self.head_dim), dtype=np.float32),
             np.concatenate(v_parts[layer], axis=0) if v_parts[layer]
             else np.zeros((0, self.n_heads, self.head_dim), dtype=np.float32))
            for layer in range(self.n_layers)
        ]

    # ------------------------------------------------------------------ #
    # 观测
    # ------------------------------------------------------------------ #
    def frame_snapshot(self):
        """返回全部物理帧的占用情况（供页面展示实际缓存页数）。"""
        return [
            {
                "frame": fid,
                "fill": int(self.fill[fid]),
                "refs": int(self.refs[fid]),
                "in_use": bool(self.refs[fid] > 0),
            }
            for fid in range(self.max_pages)
        ]
