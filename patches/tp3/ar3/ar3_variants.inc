// dsv41 TP3 (gnmac-v41/tp3/ar3/patch_ar3.py): two world_size-3 shapes for one slow link, same sentinel protocol
// as ipc_true_ring_param_kernel (16-bit payloads, kBlock region, no barriers: each 16-byte pack carries its own
// arrival signal, the receiver resets the slot right after reading it, so the region is clean on exit).
// Slot layout, per epoch, in the receiving rank's scratch: slot k (stride rank_stride_packs) holds what sender k
// wrote, at the pack's own index in the row. Senders write disjoint index ranges into one slot, so nothing overlaps.
// The slow rank is world_size - 1 by convention (order CUDA_VISIBLE_DEVICES so the x4 card is last).
// Sums run in member order ((x0 + x1) + x2) by exactly one rank per pack and are broadcast, so every rank ends
// with the same bits.
// Epoch safety without barriers (both kernels): a rank starts call n + 2 only after it received data of call n + 1
// from every rank it writes to, and each of those sent it from inside call n + 1, i.e. after finishing call n.

// kPair: ranks 0 and 1 each own half the row (0: [0, h), 1: [h, n), h = n / 2); the slow rank owns nothing.
// Traffic per rank in rows: slow rank 1 out / 1 in (one half to each owner and back); owners 1.5 out / 1.5 in.
// Two dependent hops, versus four for the ring.
template <typename T, bool UsePdl>
__global__ __launch_bounds__(1024, 1) void ipc_pair3_param_kernel(
    const PushOneshotParamData<T> __grid_constant__ params) {
  static_assert(sizeof(T) == 2, "16-bit payloads only");
  pdl_grid_sync_const<UsePdl>();
  int32_t* epoch_slot = params.epoch_slots + blockIdx.x;
  const int epoch = advance_scratch_epoch(params.scratch_state, epoch_slot);
  const int rank = params.rank;
  const int n = params.num_packs, h = n / 2, S = params.rank_stride_packs;
  uint4 const* input = reinterpret_cast<uint4 const*>(params.input);
  uint4* output = reinterpret_cast<uint4*>(params.output);
  const size_t eoff = static_cast<size_t>(epoch) * params.epoch_stride_packs;
  uint4* local = reinterpret_cast<uint4*>(params.tmp_ptrs[rank]) + eoff;
  // what this rank writes into peer p lands in p's slot `rank`
  uint4* to0 = reinterpret_cast<uint4*>(params.tmp_ptrs[0]) + eoff + static_cast<size_t>(rank) * S;
  uint4* to1 = reinterpret_cast<uint4*>(params.tmp_ptrs[1]) + eoff + static_cast<size_t>(rank) * S;
  uint4* to2 = reinterpret_cast<uint4*>(params.tmp_ptrs[2]) + eoff + static_cast<size_t>(rank) * S;
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;
  const uint4 reset = {0u, 0u, 0u, 0u};
  if (rank == 2) {
    for (int i = tid; i < n; i += stride) store_u4_volatile(i < h ? to0 : to1, i, clear_pos_zero_u4_16(input[i]));
    for (int i = tid; i < n; i += stride) {
      uint4* slot = local + (i < h ? 0 : S);
      uint4 v;
      do {
        v = load_u4_volatile(slot, i);
      } while (has_pos_zero_u4_16(v));
      store_u4_volatile(slot, i, reset);
      output[i] = v;
    }
  } else {
    const int q = 1 - rank;
    const int lo = rank == 0 ? 0 : h, hi = rank == 0 ? h : n;   // my half
    const int olo = rank == 0 ? h : 0, ohi = rank == 0 ? n : h;  // the other owner's half
    uint4* to_q = rank == 0 ? to1 : to0;
    uint4* from_q = local + static_cast<size_t>(q) * S;
    uint4* from_2 = local + 2 * static_cast<size_t>(S);
    for (int i = olo + tid; i < ohi; i += stride) store_u4_volatile(to_q, i, clear_pos_zero_u4_16(input[i]));
    for (int i = lo + tid; i < hi; i += stride) {
      uint4 b, c;
      do {
        b = load_u4_volatile(from_q, i);
      } while (has_pos_zero_u4_16(b));
      store_u4_volatile(from_q, i, reset);
      do {
        c = load_u4_volatile(from_2, i);
      } while (has_pos_zero_u4_16(c));
      store_u4_volatile(from_2, i, reset);
      const uint4 a = input[i];
      const uint4 v = packed_add_u4<T>(rank == 0 ? packed_add_u4<T>(a, b) : packed_add_u4<T>(b, a), c);
      output[i] = v;
      const uint4 e = clear_pos_zero_u4_16(v);
      store_u4_volatile(to_q, i, e);
      store_u4_volatile(to2, i, e);
    }
    for (int i = olo + tid; i < ohi; i += stride) {
      uint4 v;
      do {
        v = load_u4_volatile(from_q, i);
      } while (has_pos_zero_u4_16(v));
      store_u4_volatile(from_q, i, reset);
      output[i] = v;
    }
  }
  debug_commit_per_block_epoch(epoch_slot, epoch);
  pdl_grid_release_const<UsePdl>();
}

// kStar: rank 0 (an x16 card) is the hub. Leaves push their whole row to the hub, the hub sums and pushes the
// result back. Slow rank 1 out / 1 in, the hub 2 out / 2 in, two dependent hops.
template <typename T, bool UsePdl>
__global__ __launch_bounds__(1024, 1) void ipc_star3_param_kernel(
    const PushOneshotParamData<T> __grid_constant__ params) {
  static_assert(sizeof(T) == 2, "16-bit payloads only");
  pdl_grid_sync_const<UsePdl>();
  int32_t* epoch_slot = params.epoch_slots + blockIdx.x;
  const int epoch = advance_scratch_epoch(params.scratch_state, epoch_slot);
  const int rank = params.rank;
  const int n = params.num_packs, S = params.rank_stride_packs;
  uint4 const* input = reinterpret_cast<uint4 const*>(params.input);
  uint4* output = reinterpret_cast<uint4*>(params.output);
  const size_t eoff = static_cast<size_t>(epoch) * params.epoch_stride_packs;
  uint4* local = reinterpret_cast<uint4*>(params.tmp_ptrs[rank]) + eoff;
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;
  const uint4 reset = {0u, 0u, 0u, 0u};
  if (rank != 0) {
    uint4* to_hub = reinterpret_cast<uint4*>(params.tmp_ptrs[0]) + eoff + static_cast<size_t>(rank) * S;
    for (int i = tid; i < n; i += stride) store_u4_volatile(to_hub, i, clear_pos_zero_u4_16(input[i]));
    for (int i = tid; i < n; i += stride) {
      uint4 v;
      do {
        v = load_u4_volatile(local, i);
      } while (has_pos_zero_u4_16(v));
      store_u4_volatile(local, i, reset);
      output[i] = v;
    }
  } else {
    uint4* from1 = local + S;
    uint4* from2 = local + 2 * static_cast<size_t>(S);
    uint4* to1 = reinterpret_cast<uint4*>(params.tmp_ptrs[1]) + eoff;  // leaf slot 0
    uint4* to2 = reinterpret_cast<uint4*>(params.tmp_ptrs[2]) + eoff;
    for (int i = tid; i < n; i += stride) {
      uint4 b, c;
      do {
        b = load_u4_volatile(from1, i);
      } while (has_pos_zero_u4_16(b));
      store_u4_volatile(from1, i, reset);
      do {
        c = load_u4_volatile(from2, i);
      } while (has_pos_zero_u4_16(c));
      store_u4_volatile(from2, i, reset);
      const uint4 v = packed_add_u4<T>(packed_add_u4<T>(input[i], b), c);
      output[i] = v;
      const uint4 e = clear_pos_zero_u4_16(v);
      store_u4_volatile(to1, i, e);
      store_u4_volatile(to2, i, e);
    }
  }
  debug_commit_per_block_epoch(epoch_slot, epoch);
  pdl_grid_release_const<UsePdl>();
}

