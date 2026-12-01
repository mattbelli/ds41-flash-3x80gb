#!/usr/bin/env python3
"""dsv41 TP3: the prefill copy-engine owner sum (dsv41_variants/variants/dsv41_ce_ring.py) at three ranks.

Stock: the owner sum raises for any world size but 4, the startup check runs only at 4, and takes() needs
nbytes % (16 * world) == 0. At three ranks that admits only messages of a multiple of 3 rows (5120-wide rows do not
split by 3), which then raise "owner sum kernel is written for four ranks" in the middle of a prefill.
Here, at world size 3 only (four ranks unchanged):
- DSV41_CE3=1: uneven shards (two of n0 elements, 16-byte aligned, the remainder last, never more than 16 bytes x 2
  over n0), checked to fit a slot; the same owner protocol (stream memory operations for every flag, copy-engine
  copies), the stock sum4 kernel with a zero fourth operand (FP32 x0 + x1 + x2 + 0, rounded once: the same bits as a
  three-term FP32 sum); the startup check against NCCL runs at 3 too.
- DSV41_CE3=0 (default): a 3-rank group never takes the copy-engine path (NCCL), so stock's raise cannot happen.
usage: patch_ce_ring3.py <.../dsv41_variants/variants/dsv41_ce_ring.py> [--check]"""
import sys
from pathlib import Path

P = Path(sys.argv[1])
CHECK = "--check" in sys.argv
MARK = "dsv41 TP3"

CODE = '''
# dsv41 TP3 (gnmac-v41/tp3/ce3/patch_ce_ring3.py): the owner sum at three ranks with uneven shards; DSV41_CE3=1.
def _shards3(numel: int, esz: int) -> list:
    """(offset, length) in elements of the three owners' shards: two of n0 (16-byte aligned), the remainder last."""
    al = 16 // esz
    n0 = (numel // 3) // al * al
    return [(0, n0), (n0, n0), (2 * n0, numel - 2 * n0)]


_TAKES_STOCK = CeRingAllReduce.takes
_OWNER_STOCK = CeRingAllReduce.all_reduce_owner


def _takes_any(self, t: torch.Tensor) -> bool:
    if self.world != 3:
        return _TAKES_STOCK(self, t)
    if _os3.environ.get("DSV41_CE3", "0") != "1":
        return False
    if not t.is_cuda or t.dtype not in DTYPES or not t.is_contiguous() or torch.cuda.is_current_stream_capturing():
        return False
    esz = t.element_size()
    nbytes = t.numel() * esz
    sh = _shards3(t.numel(), esz)
    return nbytes % 16 == 0 and sh[0][1] > 0 and max(n for _, n in sh) * esz <= self.slot_bytes


def _owner_any(self, t: torch.Tensor) -> torch.Tensor:
    if self.world != 3:
        return _OWNER_STOCK(self, t)
    out = torch.empty_like(t)
    self.epoch += 1
    e = self.epoch
    world, rank = 3, self.rank
    esz = t.element_size()
    sh = _shards3(t.numel(), esz)
    stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
    flags, scratch, inp, o = self.flags, self.scratch, t.data_ptr(), out.data_ptr()
    base = self.owner_flags0
    ready = lambda r, sender: base + _slot_index(world, sender, r) * FLAG_STRIDE_BYTES      # noqa: E731
    stepf = lambda r, k: base + (world + k) * FLAG_STRIDE_BYTES                             # noqa: E731
    peers = [(rank + d) % world for d in range(1, world)]

    def wv(addr, v):
        rc = self._wv(stream, addr, v, 0)
        if rc != 0:
            raise RuntimeError(f"cuStreamWriteValue32 failed: {rc}")

    def wt(addr, v):
        rc = self._wt(stream, addr, v, 0)
        if rc != 0:
            raise RuntimeError(f"cuStreamWaitValue32 failed: {rc}")

    for q in peers:
        wv(flags[q] + ready(q, rank), e)
    for q in peers:
        wt(flags[rank] + ready(rank, q), e)
    for q in peers:                       # reduce-scatter: shard q to rank q
        k = _slot_index(world, rank, q)
        self._copy(scratch[q] + k * self.slot_bytes, inp + sh[q][0] * esz, sh[q][1] * esz, stream.value)
        wv(flags[q] + stepf(q, k), e)
    parts = []
    for s_ in range(world):
        if s_ == rank:
            parts.append(inp + sh[rank][0] * esz)
            continue
        k = _slot_index(world, s_, rank)
        wt(flags[rank] + stepf(rank, k), e)
        parts.append(scratch[rank] + k * self.slot_bytes)
    zeros = getattr(self, "_dsv41_zeros", None)
    if zeros is None:
        zeros = self._dsv41_zeros = torch.zeros(self.slot_bytes, dtype=torch.uint8, device="cuda")
    n = sh[rank][1]
    mine = o + sh[rank][0] * esz
    self._sum4[(_cdiv(n, self.ADD_BLOCK),)](_Ptr(mine, t.dtype), *[_Ptr(p_, t.dtype) for p_ in parts],
                                           _Ptr(zeros.data_ptr(), t.dtype), n, BLOCK=self.ADD_BLOCK)
    g = world - 1
    for q in peers:                       # all-gather: my result shard to every peer
        k = g + _slot_index(world, rank, q)
        self._copy(scratch[q] + k * self.slot_bytes, mine, n * esz, stream.value)
        wv(flags[q] + stepf(q, k), e)
    for s_ in peers:
        k = g + _slot_index(world, s_, rank)
        wt(flags[rank] + stepf(rank, k), e)
        self._copy(o + sh[s_][0] * esz, scratch[rank] + k * self.slot_bytes, sh[s_][1] * esz, stream.value)
    return out


import os as _os3  # noqa: E402
CeRingAllReduce.takes = _takes_any
CeRingAllReduce.all_reduce_owner = _owner_any

'''

s = P.read_text()
if MARK in s:
    print("already patched", P)
    sys.exit(0)
pairs = [
    ("\nSETATTR: list = []\n", CODE + "\nSETATTR: list = []\n"),
    ("    if _tp().world_size == 4:\n        _startup_check()\n",
     "    if _tp().world_size == 4 or (_tp().world_size == 3 and _os.environ.get(\"DSV41_CE3\", \"0\") == \"1\"):  # dsv41 TP3\n"
     "        _startup_check()\n"),
]
bad = [o[:60] for o, _ in pairs if s.count(o) != 1]
if bad:
    print("FAIL anchors:", bad)
    sys.exit(1)
if CHECK:
    print("ce3 patch check OK", P)
    sys.exit(0)
for o, n in pairs:
    s = s.replace(o, n)
P.write_text(s)
print("patched", P)
