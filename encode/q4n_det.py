#!/usr/bin/env python3
"""q4n_det.py SRC_ROOT - make his A4NX beam encoder repeatable (addendum 1, lesson 8). Exact-text edits, each must
match once; his licence notices are untouched.

Why: q4n_beam keeps the B best trellis classes per step. Its compaction hands out beam slots with atomicAdd(&cnt_s, 1),
so (a) which of several EXACTLY tied candidates at the threshold are kept and (b) which of several tied final paths
wins the argmin depend on thread timing. Exact ties are common: many states decode to the same four values. Measured:
the same 16 experts at 2.5 bpw on V100 card 0 and card 1 gave 47 of 48 projections identical; expert 7 up differed in
485 of 46,080 tiles (proxy error 0.008804 vs 0.008805).
Fix (only with -DQ4N_DETERMINISTIC, set by q4n_codec.ext() when Q4N_DETERMINISTIC=1, built under its own JIT name):
the two compaction passes assign slots in class-index order with a block-wide ballot scan, so the kept set and slot
order are a function of the costs alone. Costs, threshold and candidate sets are unchanged; among exact ties the
lowest class index now wins instead of the first thread to arrive."""
import sys, os
root = sys.argv[1]
cu = os.path.join(root, "exllamav3/modules/quant/exl3_lib/q4n_quant.cu")
py = os.path.join(root, "exllamav3/modules/quant/exl3_lib/q4n_codec.py")
EDITS = {cu: [(
"""      const unsigned int thr = prefix_s;
      for (int pass = 0; pass < 2; ++pass) {
        for (int i = threadIdx.x; i < NQ; i += blockDim.x) {
          const unsigned long long key = mc[i];
          if (key == ~0ull) continue;
          const unsigned int hi = (unsigned int)(key >> 32);
          if (pass == 0 ? hi < thr : hi == thr) {
            const unsigned int idx = atomicAdd(&cnt_s, 1u);
            if (idx < (unsigned int)B) {
              const uint32_t st = (uint32_t)(key & 0xffffffffull);
              back[t * B + idx] = st;
              act_cost[idx] = __uint_as_float(hi);
              act_class[idx] = (int)(st & (NQ - 1));
            }
          }
        }
        __syncthreads();
      }
""",
"""      const unsigned int thr = prefix_s;
#ifdef Q4N_DETERMINISTIC
      // [a4nx-ds41 q4n_det] slots in class-index order (block-wide ballot scan), not in atomic arrival order
      __shared__ unsigned int wsum_s[32];
      const int dlane = threadIdx.x & 31, dwarp = threadIdx.x >> 5, dnw = blockDim.x >> 5;
      for (int pass = 0; pass < 2; ++pass) {
        for (int base = 0; base < NQ; base += blockDim.x) {
          const int i = base + threadIdx.x;
          bool sel = false;
          unsigned long long key = ~0ull;
          if (i < NQ) {
            key = mc[i];
            if (key != ~0ull) {
              const unsigned int hi = (unsigned int)(key >> 32);
              sel = (pass == 0) ? (hi < thr) : (hi == thr);
            }
          }
          const unsigned int bal = __ballot_sync(0xffffffffu, sel);
          if (dlane == 0) wsum_s[dwarp] = __popc(bal);
          __syncthreads();
          unsigned int off = cnt_s, tot = 0u;
          for (int w = 0; w < dnw; ++w) { if (w < dwarp) off += wsum_s[w]; tot += wsum_s[w]; }
          if (sel) {
            const unsigned int idx = off + __popc(bal & ((1u << dlane) - 1u));
            if (idx < (unsigned int)B) {
              const uint32_t st = (uint32_t)(key & 0xffffffffull);
              back[t * B + idx] = st;
              act_cost[idx] = __uint_as_float((unsigned int)(key >> 32));
              act_class[idx] = (int)(st & (NQ - 1));
            }
          }
          __syncthreads();
          if (threadIdx.x == 0) cnt_s += tot;
          __syncthreads();
        }
      }
#else
      for (int pass = 0; pass < 2; ++pass) {
        for (int i = threadIdx.x; i < NQ; i += blockDim.x) {
          const unsigned long long key = mc[i];
          if (key == ~0ull) continue;
          const unsigned int hi = (unsigned int)(key >> 32);
          if (pass == 0 ? hi < thr : hi == thr) {
            const unsigned int idx = atomicAdd(&cnt_s, 1u);
            if (idx < (unsigned int)B) {
              const uint32_t st = (uint32_t)(key & 0xffffffffull);
              back[t * B + idx] = st;
              act_cost[idx] = __uint_as_float(hi);
              act_class[idx] = (int)(st & (NQ - 1));
            }
          }
        }
        __syncthreads();
      }
#endif
""")],
py: [(
"""        _ext = load("q4n_quant", [os.path.join(here, "q4n_quant.cu")],
                    extra_cuda_cflags = ["-O3", "-arch=" + os.environ.get("Q4N_ARCH", "sm_80"), "--expt-relaxed-constexpr"], verbose = False)""",
"""        det = os.environ.get("Q4N_DETERMINISTIC", "0") == "1"   # [a4nx-ds41 q4n_det]
        _ext = load("q4n_quant_det" if det else "q4n_quant", [os.path.join(here, "q4n_quant.cu")],
                    extra_cuda_cflags = ["-O3", "-arch=" + os.environ.get("Q4N_ARCH", "sm_80"), "--expt-relaxed-constexpr"]
                    + (["-DQ4N_DETERMINISTIC"] if det else []), verbose = False)""")]}
for path, edits in EDITS.items():
    s = open(path).read()
    if "[a4nx-ds41 q4n_det]" in s:
        print("already patched", path); continue
    for old, new in edits:
        assert s.count(old) == 1, f"anchor not found once in {path}: {old[:60]!r}"
        s = s.replace(old, new)
    open(path, "w").write(s); print("patched", path)
