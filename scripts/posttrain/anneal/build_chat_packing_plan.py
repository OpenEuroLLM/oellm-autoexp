#!/usr/bin/env python3
"""Chat-aware packing plans for the single-phase anneal (docs/nucleus_hybrid_posttraining/anneal_packing.md):
no conversation is ever cut.

Megatron packs every blend dataset by concatenating its shuffled documents and cutting the stream into 64k samples.
A conversation that straddles a cut loses its continuation (the masked tail weighs 0, `drop_continued`): measured
on the real shards, 14 % of the reasoning loss tokens and ~70 % of the 32-60k long-context answer tokens
(anneal_hub_actions.md §1.1). This builder writes Megatron packing plans (--packing-plan-path,
megatron/core/datasets/packing_plan.py) that serve, in place of every CHAT sample of the phase (a blend dataset
with a .lossmask sidecar), a sequence of WHOLE conversations:

    build_chat_packing_plan.py --data-args-path <anneal mix> --data-cache-path <cache> \\
        --seq-length 65536 --global-batch-size 1024 --train-iters 119349 --phase-start 111899 \\
        --ref-dp 512 --ref-mbs 1 --out <plan dir> [--window 500] [--max-cpu-s 250]

What it does (deterministic, no random numbers; resumable per window with a carried state):
1. Replays the run's sampler (cds_data.StepSampler, exact) step by step: the blended sample indices of every step
   of the phase, their datasets and document pieces (cds_data.BlendStream, read from the run's index cache).
2. Text samples are NOT touched (no plan slot): Megatron serves them exactly as without the plan.
3. Chat samples: every conversation whose START (virtual offset 0, the BOS with --dataloader-add-bos) lies in a
   chat sample of the phase is one conversation occurrence, taken WHOLE (its continuation pieces in other samples
   are dropped there: they are placed with their start). A conversation longer than a sequence (seq + 1 tokens) is
   truncated at its last assistant-turn end that fits (from the sidecar: the last loss token followed by a
   non-loss token) and its later turns are dropped; without any complete turn it is dropped.
4. Every chat slot, in step order, gets one sequence: the oldest pending conversation of the slot's own dataset
   (else, or when the oldest of all chat datasets has waited more than --max-lag chat slots, that one), then best
   fit: the longest pending conversation of the same dataset that still fits, then (--cross-fill, default) of any
   chat dataset, among the conversations that arrived up to --lookahead chat slots ahead (also across the window
   boundary: the next window's first slots arrive early, the state remembers them). The gap that is left is filled with TEXT (--filler): the next
   samples the blend never draws of single-epoch text datasets (blend weight proportional, cut to the gap), so no
   token of the phase's own samples is used twice and no capped (multi-epoch) dataset gets an extra epoch.
   There is no padding.
5. Conversations not placed by the window's end are carried to the next window (the state file); at the phase's
   last step the remainder is dropped (reported).

Each window [w0, w1) is one plan directory <out>/ck<w0>_<w1> (format 1, "token_dataset_ids": true so
--log-loss-groups attributes the filler tokens to their own dataset), with stats.json. Megatron checks the plan's
blend hash and sampler geometry against the run; the plans cover the phase contiguously (the run exits at their
end unless --packing-plan-at-end continue). Boundaries: --packing-plan-boundaries group: every conversation and every
filler piece is its own cu_seqlens segment (document masking, as without plans) except the conversations of one
related-document group, which share one segment (attention across them).

Related-document groups (<prefix>.docgroup.npz next to the .lossmask, written by write_doc_groups(): several
sessions of one user / project, tool sessions in one workspace, chats about one long document): the first
conversation of a group that starts in the phase brings the whole group (training-split members, document order),
packed adjacently as one unit; a group longer than a sequence is cut at conversation boundaries into units that fit
(the masking restarts between them). Its other members are skipped when their own starts come (once per
occurrence: another epoch brings the group again).

Resume: a window already written is skipped (its state file is the carry); --max-cpu-s stops after the window that
crosses the budget with exit code 3 (the MN5 login node kills processes at 300 s CPU): rerun until exit 0.
Check: check_chat_packing_plan.py (invariants + what Megatron's PackingPlanDataset serves).
"""

from __future__ import annotations

import argparse
import bisect
import json
import os
import pickle
import resource
import sys
import time
from collections import deque

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "korbi", "cross_doc_seqs"))
from cds_data import BlendStream, SamplerGeometry, StepSampler, find_cache_entry, read_blend  # noqa: E402

KIND = "chat_whole_v1"


def cpu_seconds() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_utime + r.ru_stime


def has_sidecar(prefix: str) -> bool:
    return os.path.exists(prefix + ".lossmask.json")


class Sidecar:
    """Loss weights of a chat dataset (<prefix>.lossmask, one uint8 level per .bin token; Megatron
    loss_mask_sidecar.py format), numpy only."""

    def __init__(self, prefix: str, tokens):
        self.meta = json.load(open(prefix + ".lossmask.json"))
        assert self.meta.get("format") == "oellm-lossmask-v1", prefix
        self.weights = np.asarray(self.meta.get("weights") or [0.0, 1.0], np.float32)
        self.path = prefix + ".lossmask"
        self.tokens = tokens
        self._mm = None

    def doc_weights(self, doc: int) -> np.ndarray:
        """Weights of the document's .bin tokens (real coordinates, no BOS)."""
        if self._mm is None:
            self._mm = np.memmap(self.path, dtype=np.uint8, mode="r")
        start = int(self.tokens.pointers[doc]) // self.tokens.dtype.itemsize
        n = int(self.tokens.lengths[doc])
        return self.weights[np.asarray(self._mm[start:start + n])]


DOCGROUP_SUFFIX = ".docgroup.npz"


def write_doc_groups(prefix: str, group_ids, pointers=None) -> int:
    """Write <prefix>.docgroup.npz, the related-document groups of a token dataset (anneal_packing.md §5):
    ``group_ids`` has one entry per document in .idx order (None / "" = no group; any other string or int = the
    group: documents with equal values form one group, in document order). Stored by the documents' .bin byte
    pointers (so a view of the dataset, which keeps the pointers, finds its documents' groups) with a 63-bit hash
    of the id. Returns the number of grouped documents."""
    import hashlib

    if pointers is None:
        sys.path.insert(0, os.path.join(HERE, "..", "..", "korbi", "cross_doc_seqs"))
        from cds_data import IndexedTokens

        pointers = IndexedTokens(prefix).pointers
    pointers = np.asarray(pointers, np.int64)
    assert len(group_ids) == len(pointers), f"{len(group_ids)} group ids for {len(pointers)} documents"
    ptr, grp = [], []
    for p, g in zip(pointers.tolist(), group_ids):
        if g is None or g == "":
            continue
        h = int.from_bytes(hashlib.blake2b(str(g).encode(), digest_size=8).digest(), "little") & ((1 << 63) - 1)
        ptr.append(p)
        grp.append(h)
    order = np.argsort(np.asarray(ptr, np.int64), kind="stable")
    tmp = prefix + ".docgroup.tmp.npz"
    np.savez(tmp, format=np.array("oellm-docgroup-v1"), pointer=np.asarray(ptr, np.int64)[order],
             group=np.asarray(grp, np.int64)[order])
    os.replace(tmp, prefix + DOCGROUP_SUFFIX)
    return len(ptr)


class DocGroups:
    """Related-document groups of one chat dataset: doc -> the group's documents (in document order), restricted
    to the documents of the dataset's training split."""

    def __init__(self, prefix: str, tokens, split_range: tuple[int, int]):
        z = np.load(prefix + DOCGROUP_SUFFIX)
        assert str(z["format"]) == "oellm-docgroup-v1", prefix
        ptr = np.asarray(tokens.pointers, np.int64)
        j = np.searchsorted(z["pointer"], ptr)
        j = np.minimum(j, max(len(z["pointer"]) - 1, 0))
        hit = (len(z["pointer"]) > 0) & (z["pointer"][j] == ptr) if len(z["pointer"]) else np.zeros(len(ptr), bool)
        gid = np.where(hit, z["group"][j] if len(z["pointer"]) else 0, -1)
        lo, hi = split_range
        gid[:lo] = -1
        gid[hi:] = -1
        docs = np.nonzero(gid >= 0)[0]
        order = docs[np.argsort(gid[docs], kind="stable")]
        g = gid[order]
        bounds = np.r_[0, np.nonzero(g[1:] != g[:-1])[0] + 1, len(g)]
        self.gid = gid
        self.members: dict[int, np.ndarray] = {}
        for a, b in zip(bounds[:-1], bounds[1:]):
            if b - a > 1:
                self.members[int(g[a])] = order[a:b]
        self.num_groups = len(self.members)

    def of(self, doc: int):
        g = int(self.gid[doc])
        return None if g < 0 else self.members.get(g)


def turn_cut(w: np.ndarray, cap: int) -> int:
    """Largest L <= cap such that the prefix [0, L) of a conversation with per-token loss weights ``w``
    (virtual coordinates) ends right after a complete assistant turn: w[L-1] > 0 and (L == len(w) or
    w[L] == 0). 0 if there is none."""
    lim = min(cap, len(w))
    if lim <= 0:
        return 0
    pos = w[:lim] > 0
    nxt = np.empty(lim, bool)
    nxt[: lim - 1] = w[1:lim] == 0
    nxt[lim - 1] = True if lim == len(w) else bool(w[lim] == 0)
    idx = np.nonzero(pos & nxt)[0]
    return int(idx[-1]) + 1 if len(idx) else 0


# ------------------------------------------------------------------------------------------- pending
class Pending:
    """Units (one conversation, or adjacent conversations of one related-document group) that arrived and are not
    placed yet: per chat dataset a FIFO (arrival order) and a length-sorted list, plus the same over all chat
    datasets. Ids increase with arrival."""

    def __init__(self):
        self.conv: dict[int, tuple] = {}  # id -> (ds, parts ((doc, length), ...), length, arrival slot)
        self.fifo: dict[int, deque] = {}
        self.gfifo: deque = deque()
        self.sorted: dict[int, list] = {}
        self.gsorted: list = []
        self.next_id = 0

    def add(self, ds: int, parts: tuple, length: int, arrival: int, cid: int | None = None) -> None:
        cid = self.next_id if cid is None else cid
        self.next_id = max(self.next_id, cid + 1)
        self.conv[cid] = (ds, tuple(tuple(x) for x in parts), length, arrival)
        self.fifo.setdefault(ds, deque()).append(cid)
        self.gfifo.append(cid)
        bisect.insort(self.sorted.setdefault(ds, []), (length, cid))
        bisect.insort(self.gsorted, (length, cid))

    def remove(self, cid: int) -> tuple:
        ds, parts, length, arrival = self.conv.pop(cid)
        for lst in (self.sorted[ds], self.gsorted):
            i = bisect.bisect_left(lst, (length, cid))
            assert lst[i] == (length, cid)
            del lst[i]
        return ds, parts, length, arrival

    def oldest(self, ds: int | None) -> int | None:
        q = self.gfifo if ds is None else self.fifo.get(ds)
        while q:
            if q[0] in self.conv:
                return q[0]
            q.popleft()
        return None

    def best_fit(self, ds: int | None, room: int) -> int | None:
        lst = self.gsorted if ds is None else self.sorted.get(ds)
        if not lst:
            return None
        i = bisect.bisect_right(lst, (room, 1 << 62)) - 1
        return lst[i][1] if i >= 0 else None

    def __len__(self) -> int:
        return len(self.conv)

    def tokens(self) -> int:
        return sum(c[2] for c in self.conv.values())

    def dump(self) -> list:
        return [(cid, *self.conv[cid]) for cid in sorted(self.conv)]

    @classmethod
    def load(cls, rows: list, next_id: int) -> "Pending":
        p = cls()
        for cid, ds, parts, length, arrival in rows:
            p.add(ds, parts, length, arrival, cid=cid)
        p.next_id = next_id
        return p


# -------------------------------------------------------------------------------------------- filler
class Filler:
    """Text to fill the gaps: the samples the blend never draws (dsi >= the blend's count) of single-epoch text
    datasets, dataset chosen by blend weight (greedy deficit, as Megatron's blending), cut to the gap sizes."""

    def __init__(self, stream: BlendStream, eligible: dict[int, tuple[int, int, float]]):
        self.stream = stream
        self.eligible = eligible  # ds -> (first dsi, end dsi, weight)
        self.next = {d: e[0] for d, e in eligible.items()}
        self.drawn = {d: 0 for d in eligible}
        self.queue: deque = deque()  # [ds, doc, off, len] pieces
        self.tokens = 0

    def _draw(self) -> None:
        live = [d for d in sorted(self.eligible) if self.next[d] < self.eligible[d][1]]
        assert live, "text filler exhausted: no single-epoch text dataset has undrawn samples left"
        total = sum(self.drawn.values()) + 1
        wsum = sum(self.eligible[d][2] for d in live)
        d = max(live, key=lambda x: (self.eligible[x][2] / wsum * total - self.drawn[x], -x))
        for doc, off, n in self.stream.dataset_pieces(d, self.next[d]):
            self.queue.append([d, doc, off, n])
        self.next[d] += 1
        self.drawn[d] += 1

    def take(self, n: int) -> list[tuple[int, int, int, int]]:
        out = []
        while n > 0:
            if not self.queue:
                self._draw()
            piece = self.queue[0]
            k = min(n, piece[3])
            out.append((piece[0], piece[1], piece[2], k))
            if k == piece[3]:
                self.queue.popleft()
            else:
                piece[2] += k
                piece[3] -= k
            n -= k
        self.tokens += sum(x[3] for x in out)
        return out

    def state(self) -> dict:
        return {"next": self.next, "drawn": self.drawn, "queue": [list(p) for p in self.queue], "tokens": self.tokens}

    def restore(self, st: dict) -> None:
        self.next = {int(k): v for k, v in st["next"].items()}
        self.drawn = {int(k): v for k, v in st["drawn"].items()}
        self.queue = deque([list(p) for p in st["queue"]])
        self.tokens = st["tokens"]


# ---------------------------------------------------------------------------------------------- core
class ChatPacker:
    """The per-slot packing (pure: the source of slots and the filler are injected; unit-tested alone)."""

    def __init__(self, capacity: int, filler, lookahead: int = 128, cross_fill: bool = True,
                 long_chat: str = "truncate", doc_weights=None, max_lag: int | None = 128, groups=None,
                 doc_length=None):
        self.C = capacity
        self.groups = groups or {}  # ds -> DocGroups
        self.doc_length = doc_length  # (ds, doc) -> full virtual length (group members)
        self.owed: dict = {}  # (ds, doc) -> occurrences placed early with their group (skip at their own start)
        self.max_lag = max_lag
        self.skip = 0  # slots of the next window that already arrived (lookahead across the boundary)
        self.filler = filler
        self.lookahead = lookahead
        self.cross_fill = cross_fill
        self.long_chat = long_chat
        self.doc_weights = doc_weights  # (ds, doc) -> virtual weights (for truncation)
        self.pending = Pending()
        self.slot_counter = 0  # chat slots served so far (all windows)
        self.stats = self._zero_stats()

    @staticmethod
    def _zero_stats() -> dict:
        return {"chat_slots": 0, "convs_arrived": 0, "conv_tokens_arrived": 0, "convs_placed": 0,
                "conv_tokens_placed": 0, "convs_truncated": 0, "tokens_truncated": 0, "convs_dropped_long": 0,
                "tokens_dropped_long": 0, "continuation_tokens_skipped": 0, "convs_cross_placed": 0,
                "filler_tokens": 0, "filler_only_sequences": 0, "head_from_other_dataset": 0,
                "head_by_lag": 0, "groups_arrived": 0, "group_members_pulled": 0, "group_members_skipped": 0,
                "group_chunks": 0, "per_ds_placed_tokens": {}, "per_ds_owned_tokens": {}, "displacement": [],
                "displacement_ds": []}

    def _fit(self, ds: int, doc: int, full: int) -> int:
        """The placed length of a conversation: whole, or truncated after its last complete assistant turn that
        fits a sequence; 0 = dropped."""
        st = self.stats
        st["convs_arrived"] += 1
        st["conv_tokens_arrived"] += full
        if full <= self.C:
            return full
        cut = 0
        if self.long_chat == "truncate" and self.doc_weights is not None:
            cut = turn_cut(self.doc_weights(ds, doc), self.C)
        if cut == 0:
            st["convs_dropped_long"] += 1
            st["tokens_dropped_long"] += full
            return 0
        st["convs_truncated"] += 1
        st["tokens_truncated"] += full - cut
        return cut

    def arrive(self, ds: int, pieces, slot: int) -> None:
        """A chat slot's pieces [(doc, virtual offset, length, full virtual length)]: the starts become pending
        units. A conversation of a related-document group brings the whole group (its other members are skipped at
        their own starts), cut into units of at most a sequence at document boundaries."""
        st = self.stats
        for doc, off, n, full in pieces:
            st["per_ds_owned_tokens"][ds] = st["per_ds_owned_tokens"].get(ds, 0) + n
            if off > 0:
                st["continuation_tokens_skipped"] += n
                continue
            key = (ds, doc)
            if self.owed.get(key, 0) > 0:
                self.owed[key] -= 1
                if not self.owed[key]:
                    del self.owed[key]
                st["group_members_skipped"] += 1
                continue
            members = self.groups[ds].of(doc) if ds in self.groups else None
            if members is None:
                length = self._fit(ds, doc, full)
                if length:
                    self.pending.add(ds, ((doc, length),), length, slot)
                continue
            st["groups_arrived"] += 1
            chunks, cur, cur_len = [], [], 0
            for m in members.tolist():
                if m != doc:
                    self.owed[(ds, m)] = self.owed.get((ds, m), 0) + 1
                    st["group_members_pulled"] += 1
                length = self._fit(ds, m, full if m == doc else self.doc_length(ds, m))
                if not length:
                    continue
                if cur and cur_len + length > self.C:
                    chunks.append(cur)
                    cur, cur_len = [], 0
                cur.append((m, length))
                cur_len += length
            if cur:
                chunks.append(cur)
            st["group_chunks"] += len(chunks)
            for ch in chunks:
                self.pending.add(ds, tuple(ch), sum(x[1] for x in ch), slot)

    def _place(self, cid: int, ds_slot: int, segs: list, room: int) -> int:
        ds, parts, length, arrival = self.pending.remove(cid)
        for i, (doc, n) in enumerate(parts):  # a group's conversations: one attention segment (join)
            segs.append((ds, doc, 0, n, i > 0))
        st = self.stats
        st["convs_placed"] += len(parts)
        st["units_placed"] = st.get("units_placed", 0) + 1
        st["conv_tokens_placed"] += length
        st["per_ds_placed_tokens"][ds] = st["per_ds_placed_tokens"].get(ds, 0) + length
        st["convs_cross_placed"] += ds != ds_slot
        st["displacement"].append(self.slot_counter - arrival)
        st["displacement_ds"].append(ds)
        return room - length

    def serve(self, ds: int) -> list[tuple[int, int, int, int]]:
        """The sequence (segments (ds, doc, off, len, joins the previous segment), summing to the capacity) of the
        next chat slot of ``ds``."""
        st = self.stats
        st["chat_slots"] += 1
        segs: list = []
        room = self.C
        head = self.pending.oldest(ds)
        oldest = self.pending.oldest(None)
        if head is None:
            head = oldest
            st["head_from_other_dataset"] += head is not None
        elif (self.max_lag is not None and oldest is not None and oldest != head
              and self.slot_counter - self.pending.conv[oldest][3] > self.max_lag):
            head = oldest  # bounded delay for datasets whose conversations pack badly (e.g. 32-60k long context)
            st["head_by_lag"] += 1
        if head is not None:
            room = self._place(head, ds, segs, room)
            while room > 0:
                cid = self.pending.best_fit(ds, room)
                if cid is None and self.cross_fill:
                    cid = self.pending.best_fit(None, room)
                if cid is None:
                    break
                room = self._place(cid, ds, segs, room)
        else:
            st["filler_only_sequences"] += 1
        if room > 0:
            segs.extend((*x, False) for x in self.filler.take(room))
            st["filler_tokens"] += room
        self.slot_counter += 1
        assert sum(s[3] for s in segs) == self.C
        return segs

    def run_window(self, slots: list, ahead: list = ()) -> list[list]:
        """slots: [(ds, pieces)] in serving order -> one segment list per slot. Conversations arrive ``lookahead``
        slots ahead of the serving point, into ``ahead`` (the next window's first slots); the first ``self.skip``
        slots arrived already (the previous window's lookahead)."""
        out = []
        base = self.slot_counter
        allslots = list(slots) + list(ahead)
        arrived = self.skip
        for j, (ds, _) in enumerate(slots):
            while arrived < len(allslots) and arrived <= j + self.lookahead:
                self.arrive(allslots[arrived][0], allslots[arrived][1], base + arrived)
                arrived += 1
            out.append(self.serve(ds))
        self.skip = max(0, arrived - len(slots))
        return out

    def drop_remaining(self) -> None:
        st = self.stats
        st["convs_left_at_end"] = sum(len(c[1]) for c in self.pending.conv.values())
        st["tokens_left_at_end"] = self.pending.tokens()
        self.pending = Pending()


def summarize(st: dict, C: int) -> dict:
    out = {k: v for k, v in st.items() if k not in ("displacement", "displacement_ds")}
    d = np.asarray(st["displacement"], np.int64)
    if len(d):
        out["displacement_chat_slots"] = {q: int(np.percentile(d, q)) for q in (1, 50, 99)} | {
            "min": int(d.min()), "max": int(d.max())}
        dd = np.asarray(st["displacement_ds"], np.int64)
        out["displacement_by_ds_p50_p99_max"] = {
            str(k): [int(np.percentile(d[dd == k], 50)), int(np.percentile(d[dd == k], 99)), int(d[dd == k].max())]
            for k in np.unique(dd)}
    seq_tokens = st["chat_slots"] * C
    out["filler_fraction"] = st["filler_tokens"] / max(seq_tokens, 1)
    out["padding_tokens"] = 0
    out["per_ds_placed_tokens"] = {str(k): v for k, v in sorted(st["per_ds_placed_tokens"].items())}
    out["per_ds_owned_tokens"] = {str(k): v for k, v in sorted(st["per_ds_owned_tokens"].items())}
    return out


def merge_stats(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        if isinstance(v, dict):
            m = dict(out.get(k, {}))
            for kk, vv in v.items():
                m[kk] = m.get(kk, 0) + vv
            out[k] = m
        elif isinstance(v, list):
            out[k] = list(out.get(k, [])) + v
        else:
            out[k] = out.get(k, 0) + v
    return out


# --------------------------------------------------------------------------------------------- build
def window_dir(out: str, a: int, b: int) -> str:
    return os.path.join(out, f"ck{a:07d}_{b:07d}")


def state_path(out: str, b: int) -> str:
    return os.path.join(out, "state", f"after_ck{b:07d}.pkl")


def chat_slots_of_window(sampler, stream, is_chat, lens, bos, w0, w1):
    """[(bidx, ds, [(doc, off, len, full virtual length)])] of the window's chat slots, in serving order."""
    rows = []
    for ck in range(w0, w1):
        bidx = sampler.step_after(ck)
        dsid = np.asarray(stream.dataset_index[bidx])
        for b, d in zip(bidx[is_chat[dsid]].tolist(), dsid[is_chat[dsid]].tolist()):
            pieces = stream.dataset_pieces(d, int(stream.dataset_sample_index[b]))
            rows.append((b, d, [(doc, off, n, int(lens[d][doc]) + bos) for doc, off, n in pieces]))
    return rows


def write_plan(path: str, slot_bidx, seqs, meta: dict) -> None:
    tmp = f"{path}.tmp.{os.uname().nodename}.{os.getpid()}"
    os.makedirs(tmp, exist_ok=True)
    order = np.argsort(np.asarray(slot_bidx, np.int64), kind="stable")
    seg_ds, seg_doc, seg_off, seg_len, seg_group, ptr = [], [], [], [], [], [0]
    for segs in seqs:
        for d, doc, off, n, join in segs:
            seg_group.append(seg_group[-1] if join else len(seg_ds))
            seg_ds.append(d)
            seg_doc.append(doc)
            seg_off.append(off)
            seg_len.append(n)
        ptr.append(len(seg_ds))
    arrays = {
        "slot_bidx": np.asarray(slot_bidx, np.int64)[order],
        "slot_seq": np.arange(len(seqs), dtype=np.int64)[order],
        "seq_ptr": np.asarray(ptr, np.int64),
        "seg_ds": np.asarray(seg_ds, np.int16), "seg_doc": np.asarray(seg_doc, np.int64),
        "seg_off": np.asarray(seg_off, np.int32), "seg_len": np.asarray(seg_len, np.int32),
        "seg_group": np.asarray(seg_group, np.int64),
    }
    for k, v in arrays.items():
        np.save(os.path.join(tmp, k + ".npy"), v)
    with open(os.path.join(tmp, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    if os.path.exists(path):  # an earlier invocation died before its state file: same content, rebuilt
        import shutil

        shutil.rmtree(path)
    os.replace(tmp, path)


def filler_eligibility(entry, stream, is_chat, weights):
    """ds -> (first undrawn dsi, end, weight) of the single-epoch text datasets with undrawn samples."""
    counts = np.bincount(np.asarray(stream.dataset_index), minlength=len(weights))
    out = {}
    for d, desc in enumerate(entry.desc["datasets"]):
        if is_chat[d] or weights[d] <= 0:
            continue
        doc_index, _, shuffle_index = stream._arrays(d)
        sm = desc.get("split_matrix", [[0.0, 1.0]])[0]
        n = len(stream.tokens[d].lengths)
        split_docs = int(round(sm[1] * n)) - int(round(sm[0] * n))
        if len(doc_index) > split_docs:  # more than one epoch: the filler would add one
            continue
        if len(shuffle_index) > counts[d]:
            out[d] = (int(counts[d]), int(len(shuffle_index)), float(weights[d]))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-args-path", required=True)
    ap.add_argument("--data-cache-path", required=True)
    ap.add_argument("--blend-md5", default=None)
    ap.add_argument("--seq-length", type=int, required=True)
    ap.add_argument("--global-batch-size", type=int, required=True)
    ap.add_argument("--train-iters", type=int, required=True)
    ap.add_argument("--phase-start", type=int, required=True)
    ap.add_argument("--next-phase", type=int, default=None, help="the phase's end (next transition), if any")
    ap.add_argument("--ref-dp", type=int, required=True)
    ap.add_argument("--ref-mbs", type=int, required=True)
    ap.add_argument("--ref-gbs", type=int, default=None)
    ap.add_argument("--from-ckpt", type=int, default=None, help="default: the phase start")
    ap.add_argument("--to-ckpt", type=int, default=None, help="default: the phase end")
    ap.add_argument("--window", type=int, default=500, help="steps per plan directory")
    ap.add_argument("--lookahead", type=int, default=128, help="chat slots whose conversations are candidates")
    ap.add_argument("--max-lag", type=int, default=128,
                    help="chat slots after which the oldest conversation of any dataset heads the next sequence")
    ap.add_argument("--no-cross-fill", action="store_true", help="fill gaps only from the slot's own dataset + text")
    ap.add_argument("--long-chat", choices=("truncate", "drop"), default="truncate")
    ap.add_argument("--max-cpu-s", type=float, default=None, help="exit 3 after the window that crosses this")
    ap.add_argument("--no-preload", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    t_start, cpu0 = time.time(), cpu_seconds()
    weights, prefixes = read_blend(a.data_args_path)
    end_phase = a.next_phase or a.train_iters
    entry = find_cache_entry(a.data_cache_path, prefixes, a.seq_length, blend_md5=a.blend_md5)
    w = np.asarray(weights, np.float64)
    w /= w.sum()
    assert np.allclose(w, np.asarray(entry.desc["weights"], np.float64), atol=1e-12), "weights != cache entry"
    geo = SamplerGeometry(total_samples=entry.size, global_batch_size=a.global_batch_size, phase_start=a.phase_start,
                          ref_dp=a.ref_dp, ref_mbs=a.ref_mbs, ref_gbs=a.ref_gbs)
    data_batch = a.ref_gbs or a.global_batch_size
    n_train = (end_phase - a.phase_start) * data_batch
    assert entry.size >= n_train and entry.size - n_train <= len(prefixes), (
        f"cache entry {entry.blend_md5}: {entry.size} samples, the phase needs {n_train}")
    sampler, stream = StepSampler(geo), BlendStream(entry)
    is_chat = np.asarray([has_sidecar(p) for p in prefixes])
    assert is_chat.any(), "no dataset of the blend has a .lossmask sidecar: nothing to plan"
    chat_ds = np.nonzero(is_chat)[0].tolist()
    if not a.no_preload:  # the blend + chat datasets' index arrays (random page faults into GPFS maps cost ms each)
        stream.preload(datasets=chat_ds, threads=8)
    for d in chat_ds:
        stream.tokens[d].load_lengths()
    lens = {d: stream.tokens[d].lengths for d in chat_ds}
    bos = stream.bos
    C = a.seq_length + 1
    sidecars = {d: Sidecar(prefixes[d], stream.tokens[d]) for d in chat_ds}

    def doc_weights(ds, doc):
        wv = sidecars[ds].doc_weights(doc)
        return np.r_[np.zeros(bos, np.float32), wv]

    groups = {}
    for d in chat_ds:
        if os.path.exists(prefixes[d] + DOCGROUP_SUFFIX):
            sm = entry.desc["datasets"][d].get("split_matrix", [[0.0, 1.0]])[0]
            n = len(lens[d])
            groups[d] = DocGroups(prefixes[d], stream.tokens[d], (int(round(sm[0] * n)), int(round(sm[1] * n))))
    filler = Filler(stream, filler_eligibility(entry, stream, is_chat, w))
    assert filler.eligible, "no single-epoch text dataset with undrawn samples for the gap filler"
    packer = ChatPacker(C, filler, lookahead=a.lookahead, cross_fill=not a.no_cross_fill, long_chat=a.long_chat,
                        doc_weights=doc_weights, max_lag=a.max_lag, groups=groups,
                        doc_length=lambda ds, doc: int(lens[ds][doc]) + bos)
    f0 = a.phase_start if a.from_ckpt is None else a.from_ckpt
    t0 = end_phase if a.to_ckpt is None else a.to_ckpt
    assert a.phase_start <= f0 < t0 <= end_phase
    windows = [(x, min(x + a.window, t0)) for x in range(f0, t0, a.window)]
    os.makedirs(os.path.join(a.out, "state"), exist_ok=True)
    params = {"kind": KIND, "window": a.window, "lookahead": a.lookahead, "max_lag": a.max_lag,
              "cross_fill": not a.no_cross_fill,
              "long_chat": a.long_chat, "from_ckpt": f0, "to_ckpt": t0}
    pfile = os.path.join(a.out, "params.json")
    if os.path.exists(pfile):
        old = json.load(open(pfile))
        assert old == params, f"{a.out} was built with {old}, not {params}: use another --out"
    else:
        json.dump(params, open(pfile, "w"), indent=1)
    geometry = {"global_batch_size": a.global_batch_size, "ref_dp": a.ref_dp, "ref_mbs": a.ref_mbs,
                "ref_gbs": a.ref_gbs, "phase_start": a.phase_start, "train_iters": a.train_iters,
                "next_phase": a.next_phase}
    print(f"blend {entry.blend_md5}: {len(prefixes)} datasets ({len(chat_ds)} chat, {len(groups)} with document "
          f"groups: {sum(g.num_groups for g in groups.values())} groups), {entry.size} samples; "
          f"filler from {len(filler.eligible)} single-epoch text datasets; windows {len(windows)} x {a.window} steps",
          flush=True)
    started = False
    for i, (w0, w1) in enumerate(windows):
        path = window_dir(a.out, w0, w1)
        if not started and os.path.isdir(path) and os.path.exists(state_path(a.out, w1)):
            continue  # built by an earlier invocation
        if not started and i > 0:  # resume: the carry after the previous window
            st = pickle.load(open(state_path(a.out, w0), "rb"))
            packer.pending = Pending.load(st["pending"], st["next_id"])
            packer.slot_counter = st["slot_counter"]
            packer.skip = st["skip"]
            packer.owed = {tuple(k): v for k, v in st["owed"]}
            filler.restore(st["filler"])
        started = True
        tw, cw = time.time(), cpu_seconds()
        slots = chat_slots_of_window(sampler, stream, is_chat, lens, bos, w0, w1)
        ahead, ck = [], w1  # the next window's first chat slots (arrive early; never past the planned range)
        while len(ahead) < a.lookahead + 1 and ck < t0:
            ahead += chat_slots_of_window(sampler, stream, is_chat, lens, bos, ck, ck + 1)
            ck += 1
        packer.stats = packer._zero_stats()
        seqs = packer.run_window([(d, p) for _, d, p in slots], [(d, p) for _, d, p in ahead])
        last = w1 == end_phase
        if last:
            packer.drop_remaining()
        stats = summarize(packer.stats, C)
        stats.update(carried_convs=len(packer.pending), carried_tokens=packer.pending.tokens(),
                     seconds=round(time.time() - tw, 1), cpu_seconds=round(cpu_seconds() - cw, 1))
        meta = {"format": 1, "kind": KIND, "blend_md5": entry.blend_md5, "seq_length": a.seq_length,
                "from_ckpt": w0, "to_ckpt": w1, "geometry": geometry, "token_dataset_ids": True,
                "boundaries": "group", "params": params, "chat_datasets": chat_ds,
                "grouped_datasets": sorted(groups)}
        write_plan(path, [b for b, _, _ in slots], seqs, meta)
        with open(os.path.join(path, "stats.json"), "w") as f:
            json.dump(stats, f, indent=1)
        tmp = state_path(a.out, w1) + f".tmp.{os.getpid()}"
        with open(tmp, "wb") as f:
            pickle.dump({"pending": packer.pending.dump(), "next_id": packer.pending.next_id,
                         "slot_counter": packer.slot_counter, "skip": packer.skip,
                         "owed": sorted(packer.owed.items()), "filler": filler.state()}, f)
        os.replace(tmp, state_path(a.out, w1))
        print(f"{os.path.basename(path)}: {len(slots)} chat slots, {stats['convs_placed']} conversations placed "
              f"({stats['convs_truncated']} truncated, {stats['convs_dropped_long']} dropped long), filler "
              f"{stats['filler_fraction']:.4%}, carried {stats['carried_convs']}, {stats['cpu_seconds']} s CPU",
              flush=True)
        if a.max_cpu_s is not None and cpu_seconds() - cpu0 > a.max_cpu_s and w1 < t0:
            print(f"CPU budget {a.max_cpu_s} s used: rerun to continue", flush=True)
            return 3
    if all(os.path.isdir(window_dir(a.out, x, y)) for x, y in windows):
        tmp = os.path.join(a.out, f"complete.json.tmp.{os.getpid()}")
        with open(tmp, "w") as f:  # the anneal configs' start condition waits for this file
            json.dump({"blend_md5": entry.blend_md5, "windows": len(windows), "from_ckpt": f0, "to_ckpt": t0,
                       "params": params}, f, indent=1)
        os.replace(tmp, os.path.join(a.out, "complete.json"))
    print(f"done: {len(windows)} windows in {a.out} ({time.time() - t_start:.0f} s, {cpu_seconds() - cpu0:.0f} s CPU)",
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
