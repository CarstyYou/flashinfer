// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
#include "pcie_ipc_all_reduce.cu"

#define CE_TRY(expr) TVM_FFI_ICHECK_EQ((expr), cudaSuccess) << #expr

static void memop_check(CUresult rc) {
  const char* message = nullptr;
  cuGetErrorString(rc, &message);
  TVM_FFI_ICHECK_EQ(rc, CUDA_SUCCESS) << (message ? message : "CUDA driver error");
}

static int peer_slot(int owner, int peer) { return peer - (peer > owner); }

static int32_t* peer_flag(PcieIpcHandle* h, int owner, int slot) {
  return reinterpret_cast<int32_t*>(h->views.ce_flags[owner] + slot * fi::kCeFlagStride);
}

static char* peer_plane(PcieIpcHandle* h, int owner, int sender) {
  const size_t bytes = ((h->layout.max_payload_bytes / h->world_size + 127) / 128) * 128;
  return reinterpret_cast<char*>(h->views.ce_scratch[owner]) + peer_slot(owner, sender) * bytes;
}

__global__ void tail_wait_reusable(int32_t* consumed, int32_t* sent) {
  const int32_t previous = fi::load_volatile_i32(sent);
  while (!fi::generation_reached(fi::load_acquire_i32(consumed), previous)) {
  }
}

__global__ void tail_publish_ready(int32_t* ready) { fi::store_release_i32(ready, 1); }

static void check_input(PcieIpcHandle* h, TensorView inp, bool scatter) {
  TVM_FFI_ICHECK(h->world_size == 2 || h->world_size == 4);
  TVM_FFI_ICHECK_EQ(h->elem_size, 2);
  TVM_FFI_ICHECK_EQ(encode_dlpack_dtype(inp.dtype()), bfloat16_code);
  TVM_FFI_ICHECK_EQ(inp.ndim(), 2);
  TVM_FFI_ICHECK(inp.IsContiguous() && inp.numel() > 0);
  TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(inp.data_ptr()) % 16, 0);
  TVM_FFI_ICHECK_EQ(inp.numel() * (scatter ? 1 : h->world_size), h->max_numel);
  TVM_FFI_ICHECK_EQ(h->max_numel % (64 * h->world_size), 0);
  if (scatter) TVM_FFI_ICHECK_EQ(inp.size(0) % h->world_size, 0);
}

static int pieces_for(int64_t elements) { return fi::ce_pick_pieces(elements, elements * 2, 8, 2); }

static void push_impl(PcieIpcHandle* h, TensorView inp, bool scatter) {
  check_input(h, inp, scatter);
  const int rank = h->rank, peers = h->world_size - 1;
  const int64_t shard = scatter ? inp.numel() / h->world_size : inp.numel();
  const int pieces = pieces_for(shard);
  const size_t bytes = shard * 2 / pieces;
  auto stream = get_stream(inp.device());
  auto& ce = h->ce;
  CE_TRY(cudaEventRecord(ce.input_ready, stream));
  CE_TRY(cudaStreamWaitEvent(ce.copy_stream, ce.input_ready));
  CE_TRY(cudaStreamWaitEvent(ce.flag_stream, ce.input_ready));
  for (int step = 1; step < h->world_size; ++step) {
    const int peer = rank ^ step;
    const int local = peer_slot(rank, peer), remote = peer_slot(peer, rank);
    tail_wait_reusable<<<1, 1, 0, ce.copy_stream>>>(peer_flag(h, rank, 2 * peers + local),
                                                    h->views.ce_send_counters + 2 * local);
    const char* source =
        static_cast<const char*>(inp.data_ptr()) + (scatter ? peer * shard * 2 : 0);
    for (int piece = 0; piece < pieces; ++piece) {
      const int slot = 2 * local + piece;
      CE_TRY(cudaMemcpyAsync(peer_plane(h, peer, rank) + piece * bytes, source + piece * bytes,
                             bytes, cudaMemcpyDeviceToDevice, ce.copy_stream));
      CE_TRY(cudaEventRecord(ce.copied[slot], ce.copy_stream));
      CE_TRY(cudaStreamWaitEvent(ce.flag_stream, ce.copied[slot]));
      fi::ce_publish_flag_kernel<<<1, 1, 0, ce.flag_stream>>>(
          peer_flag(h, peer, 2 * remote + piece), h->views.ce_send_counters + slot);
    }
  }
  CE_TRY(cudaEventRecord(ce.copy_done, ce.copy_stream));
  CE_TRY(cudaEventRecord(ce.flag_done, ce.flag_stream));
  CE_TRY(cudaGetLastError());
}

static void wait_impl(PcieIpcHandle* h, TensorView inp, bool scatter) {
  check_input(h, inp, scatter);
  const int64_t shard = scatter ? inp.numel() / h->world_size : inp.numel();
  const int pieces = pieces_for(shard);
  auto stream = get_stream(inp.device());
  for (int peer = 0; peer < h->world_size; ++peer) {
    if (peer == h->rank) continue;
    for (int piece = 0; piece < pieces; ++piece) {
      const int slot = 2 * peer_slot(h->rank, peer) + piece;
      fi::ce_wait_flag_kernel<<<1, 1, 0, stream>>>(peer_flag(h, h->rank, slot),
                                                   h->views.ce_wait_counters + slot);
    }
  }
  CE_TRY(cudaGetLastError());
}

static void consumed_impl(PcieIpcHandle* h, cudaStream_t stream) {
  const int base = 2 * (h->world_size - 1);
  for (int peer = 0; peer < h->world_size; ++peer) {
    if (peer == h->rank) continue;
    fi::ce_publish_flag_kernel<<<1, 1, 0, stream>>>(
        peer_flag(h, peer, base + peer_slot(peer, h->rank)),
        h->views.ce_send_counters + base + peer_slot(h->rank, peer));
  }
  CE_TRY(cudaGetLastError());
}

static void retire_impl(PcieIpcHandle* h, cudaStream_t stream) {
  CE_TRY(cudaStreamWaitEvent(stream, h->ce.copy_done));
  CE_TRY(cudaStreamWaitEvent(stream, h->ce.flag_done));
}

void routed_push(fptr_t handle, TensorView inp) {
  ffi::CUDADeviceGuard guard(inp.device().device_id);
  push_impl(reinterpret_cast<PcieIpcHandle*>(handle), inp, true);
}

void wait_routed_ready(fptr_t handle, TensorView inp) {
  ffi::CUDADeviceGuard guard(inp.device().device_id);
  wait_impl(reinterpret_cast<PcieIpcHandle*>(handle), inp, true);
}

void publish_consumed(fptr_t handle, TensorView anchor) {
  ffi::CUDADeviceGuard guard(anchor.device().device_id);
  consumed_impl(reinterpret_cast<PcieIpcHandle*>(handle), get_stream(anchor.device()));
}

void retire_routed(fptr_t handle, TensorView anchor) {
  ffi::CUDADeviceGuard guard(anchor.device().device_id);
  retire_impl(reinterpret_cast<PcieIpcHandle*>(handle), get_stream(anchor.device()));
}

int64_t receive_scratch(fptr_t handle) {
  auto* h = reinterpret_cast<PcieIpcHandle*>(handle);
  return static_cast<int64_t>(h->views.ce_scratch[h->rank]);
}

int64_t shared_ready_pointer(fptr_t handle) {
  auto* h = reinterpret_cast<PcieIpcHandle*>(handle);
  return static_cast<int64_t>(h->views.ce_flags[h->rank]);
}

int64_t ready_slots(int64_t world_size) {
  TVM_FFI_ICHECK(world_size == 2 || world_size == 4);
  return fi::ce_flag_slots(world_size) / (world_size - 1) - 1;
}

static void shared_push_impl(fptr_t handle, TensorView inp, int64_t chunk_rows,
                             bool publish_kernel) {
  auto* h = reinterpret_cast<PcieIpcHandle*>(handle);
  ffi::CUDADeviceGuard guard(inp.device().device_id);
  check_input(h, inp, true);
  TVM_FFI_ICHECK_GT(chunk_rows, 0);
  const int rank = h->rank, peers = h->world_size - 1;
  const int64_t rows = inp.size(0) / h->world_size, width = inp.size(1);
  const int pieces = (rows + chunk_rows - 1) / chunk_rows;
  TVM_FFI_ICHECK_LE(pieces, ready_slots(h->world_size));
  auto stream = get_stream(inp.device());
  auto& ce = h->ce;
  auto address = [&](int owner, int slot) {
    return reinterpret_cast<CUdeviceptr>(peer_flag(h, owner, slot));
  };
  auto main = reinterpret_cast<CUstream>(stream), copy = reinterpret_cast<CUstream>(ce.copy_stream);
  for (int piece = 0; piece < peers * pieces; ++piece)
    memop_check(cuStreamWriteValue32(main, address(rank, piece), 0, 0));
  for (int peer = 0; peer < h->world_size; ++peer) {
    if (peer == rank) continue;
    memop_check(
        cuStreamWriteValue32(main, address(peer, peers * pieces + peer_slot(peer, rank)), 1, 0));
  }
  CE_TRY(cudaEventRecord(ce.input_ready, stream));
  CE_TRY(cudaStreamWaitEvent(ce.copy_stream, ce.input_ready));
  for (int step = 1; step < h->world_size; ++step) {
    const int peer = rank ^ step;
    const int local = peer_slot(rank, peer), remote = peer_slot(peer, rank);
    const int permit = peers * pieces + local;
    memop_check(cuStreamWaitValue32(copy, address(rank, permit), 1, CU_STREAM_WAIT_VALUE_EQ));
    memop_check(cuStreamWriteValue32(copy, address(rank, permit), 0, 0));
    const char* source = static_cast<const char*>(inp.data_ptr()) + peer * rows * width * 2;
    for (int piece = 0; piece < pieces; ++piece) {
      const int64_t start = piece * chunk_rows;
      const size_t bytes = std::min<int64_t>(chunk_rows, rows - start) * width * 2;
      CE_TRY(cudaMemcpyAsync(peer_plane(h, peer, rank) + start * width * 2,
                             source + start * width * 2, bytes, cudaMemcpyDeviceToDevice,
                             ce.copy_stream));
      auto* flag = peer_flag(h, peer, remote * pieces + piece);
      if (publish_kernel) {
        tail_publish_ready<<<1, 1, 0, ce.copy_stream>>>(flag);
      } else {
        memop_check(cuStreamWriteValue32(copy, reinterpret_cast<CUdeviceptr>(flag), 1, 0));
      }
    }
  }
  CE_TRY(cudaEventRecord(ce.copy_done, ce.copy_stream));
  CE_TRY(cudaGetLastError());
}

void shared_push(fptr_t handle, TensorView inp, int64_t chunk_rows) {
  shared_push_impl(handle, inp, chunk_rows, false);
}

void shared_push_kernel(fptr_t handle, TensorView inp, int64_t chunk_rows) {
  shared_push_impl(handle, inp, chunk_rows, true);
}

void shared_retire(fptr_t handle, TensorView anchor) {
  auto* h = reinterpret_cast<PcieIpcHandle*>(handle);
  ffi::CUDADeviceGuard guard(anchor.device().device_id);
  CE_TRY(cudaStreamWaitEvent(get_stream(anchor.device()), h->ce.copy_done));
}

void wait_shared_ready(fptr_t handle, TensorView anchor, int64_t pieces, int64_t piece) {
  auto* h = reinterpret_cast<PcieIpcHandle*>(handle);
  ffi::CUDADeviceGuard guard(anchor.device().device_id);
  TVM_FFI_ICHECK_GT(pieces, 0);
  TVM_FFI_ICHECK_LE(pieces, ready_slots(h->world_size));
  TVM_FFI_ICHECK_GE(piece, 0);
  TVM_FFI_ICHECK_LT(piece, pieces);
  auto stream = reinterpret_cast<CUstream>(get_stream(anchor.device()));
  for (int peer = 0; peer < h->world_size - 1; ++peer) {
    memop_check(cuStreamWaitValue32(
        stream, reinterpret_cast<CUdeviceptr>(peer_flag(h, h->rank, peer * pieces + piece)), 1,
        CU_STREAM_WAIT_VALUE_EQ));
  }
}

void all_gather(fptr_t handle, TensorView inp, TensorView out) {
  auto* h = reinterpret_cast<PcieIpcHandle*>(handle);
  ffi::CUDADeviceGuard guard(inp.device().device_id);
  check_input(h, inp, false);
  TVM_FFI_ICHECK_EQ(out.device().device_id, inp.device().device_id);
  TVM_FFI_ICHECK_EQ(encode_dlpack_dtype(out.dtype()), bfloat16_code);
  TVM_FFI_ICHECK(out.IsContiguous() && out.numel() == h->max_numel);
  TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(out.data_ptr()) % 16, 0);
  TVM_FFI_ICHECK_NE(inp.data_ptr(), out.data_ptr());
  const size_t bytes = inp.numel() * 2;
  auto stream = get_stream(inp.device());
  auto* output = static_cast<char*>(out.data_ptr());
  CE_TRY(cudaMemcpyAsync(output + h->rank * bytes, inp.data_ptr(), bytes, cudaMemcpyDeviceToDevice,
                         stream));
  push_impl(h, inp, false);
  wait_impl(h, inp, false);
  for (int peer = 0; peer < h->world_size; ++peer) {
    if (peer == h->rank) continue;
    CE_TRY(cudaMemcpyAsync(output + peer * bytes, peer_plane(h, h->rank, peer), bytes,
                           cudaMemcpyDeviceToDevice, stream));
  }
  consumed_impl(h, stream);
  retire_impl(h, stream);
  for (int peer = 0; peer < h->world_size; ++peer) {
    if (peer == h->rank) continue;
    const int local = peer_slot(h->rank, peer);
    tail_wait_reusable<<<1, 1, 0, stream>>>(peer_flag(h, h->rank, 2 * (h->world_size - 1) + local),
                                            h->views.ce_send_counters + 2 * local);
  }
  CE_TRY(cudaGetLastError());
}

#define RING_CUDA(expr)               \
  do {                                \
    cudaError_t rc = (expr);          \
    if (rc != cudaSuccess) return rc; \
  } while (0)

namespace flashinfer {
namespace comm {
namespace pcie_ipc {
template <typename T>
cudaError_t ce_ring_partial_push(const T* input, T* work, int64_t numel, const PeerViews& views,
                                 int rank, int world_size, const WorkspaceLayout& layout,
                                 const CeResources& ce, cudaStream_t stream, int32_t* ready,
                                 int64_t ready_stride, int64_t ready_rows, int64_t width) {
  const int64_t shard_elems = numel / world_size;
  const int pieces =
      ce_pick_pieces(shard_elems, shard_elems * sizeof(T), PackTraits<T>::kPackElems, 2);
  const int64_t piece_elems = shard_elems / pieces;
  const size_t piece_bytes = piece_elems * sizeof(T);
  const size_t slot_stride = detail::ce_slot_stride(layout, world_size);
  const int next = (rank + 1) % world_size;
  const int64_t packs = piece_elems / PackTraits<T>::kPackElems;
  const unsigned grid = static_cast<unsigned>(packs < 256 ? 1 : (packs + 255) / 256);
  const unsigned add_grid = grid > 64u ? 64u : grid;
  auto flag_at = [&](int peer, int slot) {
    return reinterpret_cast<int32_t*>(views.ce_flags[peer] + slot * kCeFlagStride);
  };
  auto scratch_at = [&](int peer, int step, int piece) {
    return reinterpret_cast<char*>(views.ce_scratch[peer]) + step * slot_stride +
           piece * piece_bytes;
  };
  RING_CUDA(cudaEventRecord(ce.input_ready, stream));
  RING_CUDA(cudaStreamWaitEvent(ce.copy_stream, ce.input_ready));
  RING_CUDA(cudaStreamWaitEvent(ce.flag_stream, ce.input_ready));
  int64_t published = 0;
  for (int k = 0; k < world_size - 1; ++k) {
    const int send_c = ((rank - k) % world_size + world_size) % world_size;
    const int recv_c = ((rank - k - 1) % world_size + world_size) % world_size;
    for (int p = 0; p < pieces; ++p) {
      const int slot = k * pieces + p;
      const int64_t off = static_cast<int64_t>(send_c) * shard_elems + p * piece_elems;
      const void* source =
          k == 0 ? static_cast<const void*>(input + off) : static_cast<const void*>(work + off);
      if (k > 0) RING_CUDA(cudaStreamWaitEvent(ce.copy_stream, ce.add_done[p]));
      RING_CUDA(cudaMemcpyAsync(scratch_at(next, k, p), source, piece_bytes,
                                cudaMemcpyDeviceToDevice, ce.copy_stream));
      RING_CUDA(cudaEventRecord(ce.copied[slot], ce.copy_stream));
      RING_CUDA(cudaStreamWaitEvent(ce.flag_stream, ce.copied[slot]));
      ce_publish_flag_kernel<<<1, 1, 0, ce.flag_stream>>>(flag_at(next, slot),
                                                          views.ce_send_counters + slot);
      ce_wait_flag_kernel<<<1, 1, 0, stream>>>(flag_at(rank, slot), views.ce_wait_counters + slot);
      if (k < world_size - 2) {
        const int64_t roff = static_cast<int64_t>(recv_c) * shard_elems + p * piece_elems;
        ce_add_kernel<T><<<add_grid, 256, 0, stream>>>(
            reinterpret_cast<uint4*>(work + roff), reinterpret_cast<const uint4*>(input + roff),
            reinterpret_cast<const uint4*>(scratch_at(rank, k, p)), packs);
        RING_CUDA(cudaEventRecord(ce.add_done[p], stream));
      } else if (ready != nullptr) {
        const int64_t rows = shard_elems / width;
        const int64_t complete_rows = ((p + 1) * piece_elems) / width;
        const int64_t count =
            p + 1 == pieces ? (rows + ready_rows - 1) / ready_rows : complete_rows / ready_rows;
        for (; published < count; ++published)
          RING_CUDA(ce_binary_write(stream, ready + published * ready_stride, 1));
      }
    }
  }
  RING_CUDA(cudaEventRecord(ce.copy_done, ce.copy_stream));
  RING_CUDA(cudaEventRecord(ce.flag_done, ce.flag_stream));
  RING_CUDA(cudaStreamWaitEvent(stream, ce.copy_done));
  RING_CUDA(cudaStreamWaitEvent(stream, ce.flag_done));
  return cudaGetLastError();
}
}  // namespace pcie_ipc
}  // namespace comm
}  // namespace flashinfer

static PcieIpcHandle* partial_handle(fptr_t handle, TensorView input, TensorView work) {
  auto* h = reinterpret_cast<PcieIpcHandle*>(handle);
  check_input(h, input, true);
  TVM_FFI_ICHECK(work.IsContiguous());
  TVM_FFI_ICHECK_EQ(encode_dlpack_dtype(work.dtype()), bfloat16_code);
  TVM_FFI_ICHECK_EQ(input.device().device_id, work.device().device_id);
  TVM_FFI_ICHECK_EQ(work.numel(), h->max_numel);
  TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(work.data_ptr()) % 16, 0);
  if (h->world_size > 2) TVM_FFI_ICHECK_NE(input.data_ptr(), work.data_ptr());
  h->launched = true;
  return h;
}

static void check_ready(TensorView ready) {
  TVM_FFI_ICHECK_EQ(encode_dlpack_dtype(ready.dtype()), int32_code);
  TVM_FFI_ICHECK_EQ(ready.ndim(), 2);
  TVM_FFI_ICHECK_EQ(ready.size(1), 1);
  TVM_FFI_ICHECK_GT(ready.size(0), 0);
  TVM_FFI_ICHECK_GT(ready.stride(0), 0);
  TVM_FFI_ICHECK_EQ(ready.stride(1), 1);
  TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(ready.data_ptr()) % 16, 0);
}

void ring_clear_shared_ready(TensorView ready) {
  ffi::CUDADeviceGuard guard(ready.device().device_id);
  check_ready(ready);
  auto* pointer = static_cast<int32_t*>(ready.data_ptr());
  for (int64_t i = 0; i < ready.size(0); ++i) {
    const auto rc =
        fi::ce_binary_write(get_stream(ready.device()), pointer + i * ready.stride(0), 0);
    TVM_FFI_ICHECK_EQ(rc, cudaSuccess) << cudaGetErrorString(rc);
  }
}

void ring_partial_push(fptr_t handle, TensorView input, TensorView work) {
  ffi::CUDADeviceGuard guard(input.device().device_id);
  auto* h = partial_handle(handle, input, work);
  const auto rc = fi::ce_ring_partial_push<__nv_bfloat16>(
      static_cast<const __nv_bfloat16*>(input.data_ptr()),
      static_cast<__nv_bfloat16*>(work.data_ptr()), input.numel(), h->views, h->rank, h->world_size,
      h->layout, h->ce, get_stream(input.device()), nullptr, 0, 0, input.size(1));
  TVM_FFI_ICHECK_EQ(rc, cudaSuccess) << cudaGetErrorString(rc);
}

void ring_shared_partial_push(fptr_t handle, TensorView input, TensorView work, TensorView ready,
                              int64_t ready_rows) {
  ffi::CUDADeviceGuard guard(input.device().device_id);
  auto* h = partial_handle(handle, input, work);
  check_ready(ready);
  TVM_FFI_ICHECK_EQ(ready.device().device_id, input.device().device_id);
  TVM_FFI_ICHECK_GT(ready_rows, 0);
  const int64_t rows = input.size(0) / h->world_size;
  TVM_FFI_ICHECK_EQ(ready.size(0), (rows + ready_rows - 1) / ready_rows);
  const auto rc = fi::ce_ring_partial_push<__nv_bfloat16>(
      static_cast<const __nv_bfloat16*>(input.data_ptr()),
      static_cast<__nv_bfloat16*>(work.data_ptr()), input.numel(), h->views, h->rank, h->world_size,
      h->layout, h->ce, get_stream(input.device()), static_cast<int32_t*>(ready.data_ptr()),
      ready.stride(0), ready_rows, input.size(1));
  TVM_FFI_ICHECK_EQ(rc, cudaSuccess) << cudaGetErrorString(rc);
}

int64_t ring_final_partial_pointer(fptr_t handle) {
  auto* h = reinterpret_cast<PcieIpcHandle*>(handle);
  const size_t offset = (h->world_size - 2) * fi::detail::ce_slot_stride(h->layout, h->world_size);
  return static_cast<int64_t>(h->views.ce_scratch[h->rank] + offset);
}

void ring_partial_retire(fptr_t handle, TensorView anchor) {
  auto* h = reinterpret_cast<PcieIpcHandle*>(handle);
  ffi::CUDADeviceGuard guard(anchor.device().device_id);
  auto stream = get_stream(anchor.device());
  auto flag_at = [&](int peer, int slot) {
    return reinterpret_cast<int32_t*>(h->views.ce_flags[peer] + slot * fi::kCeFlagStride);
  };
  const int hs = fi::ce_handshake_slot(h->world_size);
  const int prev = (h->rank - 1 + h->world_size) % h->world_size;
  fi::ce_publish_flag_kernel<<<1, 1, 0, stream>>>(flag_at(prev, hs),
                                                  h->views.ce_send_counters + hs);
  fi::ce_wait_flag_kernel<<<1, 1, 0, stream>>>(flag_at(h->rank, hs),
                                               h->views.ce_wait_counters + hs);
  const auto rc = cudaGetLastError();
  TVM_FFI_ICHECK_EQ(rc, cudaSuccess) << cudaGetErrorString(rc);
}

static void ring_all_gather_impl(PcieIpcHandle* h, __nv_bfloat16* output, cudaStream_t stream) {
  const int world = h->world_size, rank = h->rank;
  const int64_t shard = h->max_numel / world;
  const int pieces =
      fi::ce_pick_pieces(shard, shard * 2, fi::PackTraits<__nv_bfloat16>::kPackElems, 2);
  const int64_t piece_elems = shard / pieces;
  const size_t piece_bytes = piece_elems * 2;
  const size_t stride = fi::detail::ce_slot_stride(h->layout, world);
  auto& ce = h->ce;
  auto scratch = [&](int peer, int step, int piece) {
    return reinterpret_cast<char*>(h->views.ce_scratch[peer]) + step * stride + piece * piece_bytes;
  };
  CE_TRY(cudaEventRecord(ce.input_ready, stream));
  CE_TRY(cudaStreamWaitEvent(ce.copy_stream, ce.input_ready));
  CE_TRY(cudaStreamWaitEvent(ce.flag_stream, ce.input_ready));
  for (int iteration = 0; iteration < world - 1; ++iteration) {
    const int k = world - 1 + iteration;
    const int send = (rank + 1 - iteration + world) % world;
    const int receive = (rank - iteration + world) % world;
    for (int piece = 0; piece < pieces; ++piece) {
      const int slot = k * pieces + piece;
      if (iteration > 0) CE_TRY(cudaStreamWaitEvent(ce.copy_stream, ce.add_done[piece]));
      CE_TRY(cudaMemcpyAsync(scratch((rank + 1) % world, k, piece),
                             output + send * shard + piece * piece_elems, piece_bytes,
                             cudaMemcpyDeviceToDevice, ce.copy_stream));
      CE_TRY(cudaEventRecord(ce.copied[slot], ce.copy_stream));
      CE_TRY(cudaStreamWaitEvent(ce.flag_stream, ce.copied[slot]));
      fi::ce_publish_flag_kernel<<<1, 1, 0, ce.flag_stream>>>(
          peer_flag(h, (rank + 1) % world, slot), h->views.ce_send_counters + slot);
      fi::ce_wait_flag_kernel<<<1, 1, 0, stream>>>(peer_flag(h, rank, slot),
                                                   h->views.ce_wait_counters + slot);
      CE_TRY(cudaMemcpyAsync(output + receive * shard + piece * piece_elems,
                             scratch(rank, k, piece), piece_bytes, cudaMemcpyDeviceToDevice,
                             stream));
      CE_TRY(cudaEventRecord(ce.add_done[piece], stream));
    }
  }
  CE_TRY(cudaEventRecord(ce.copy_done, ce.copy_stream));
  CE_TRY(cudaEventRecord(ce.flag_done, ce.flag_stream));
  CE_TRY(cudaStreamWaitEvent(stream, ce.copy_done));
  CE_TRY(cudaStreamWaitEvent(stream, ce.flag_done));
  const int hs = fi::ce_handshake_slot(world);
  fi::ce_publish_flag_kernel<<<1, 1, 0, stream>>>(peer_flag(h, (rank - 1 + world) % world, hs),
                                                  h->views.ce_send_counters + hs);
  fi::ce_wait_flag_kernel<<<1, 1, 0, stream>>>(peer_flag(h, rank, hs),
                                               h->views.ce_wait_counters + hs);
  CE_TRY(cudaGetLastError());
}

void ring_all_gather(fptr_t handle, TensorView output) {
  auto* h = reinterpret_cast<PcieIpcHandle*>(handle);
  ffi::CUDADeviceGuard guard(output.device().device_id);
  TVM_FFI_ICHECK(h->world_size == 2 || h->world_size == 4);
  TVM_FFI_ICHECK(output.IsContiguous());
  TVM_FFI_ICHECK_EQ(encode_dlpack_dtype(output.dtype()), bfloat16_code);
  TVM_FFI_ICHECK_EQ(output.numel(), h->max_numel);
  TVM_FFI_ICHECK_EQ(output.numel() % (64 * h->world_size), 0);
  h->launched = true;
  ring_all_gather_impl(h, static_cast<__nv_bfloat16*>(output.data_ptr()),
                       get_stream(output.device()));
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(ring_clear_shared_ready, ring_clear_shared_ready);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(ring_partial_push, ring_partial_push);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(ring_shared_partial_push, ring_shared_partial_push);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(ring_final_partial_pointer, ring_final_partial_pointer);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(ring_partial_retire, ring_partial_retire);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(ring_all_gather, ring_all_gather);

#undef RING_CUDA

int64_t ring_configure_comm_carveout() {
  const void* functions[] = {reinterpret_cast<const void*>(fi::ce_wait_flag_kernel),
                             reinterpret_cast<const void*>(fi::ce_publish_flag_kernel),
                             reinterpret_cast<const void*>(fi::ce_add_kernel<__nv_bfloat16>)};
  cudaFuncAttributes attributes{};
  for (const void* function : functions) {
    auto rc = cudaFuncSetAttribute(function, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    TVM_FFI_ICHECK_EQ(rc, cudaSuccess) << cudaGetErrorString(rc);
    rc = cudaFuncGetAttributes(&attributes, function);
    TVM_FFI_ICHECK_EQ(rc, cudaSuccess) << cudaGetErrorString(rc);
    TVM_FFI_ICHECK_EQ(attributes.preferredShmemCarveout, 100);
  }
  return attributes.preferredShmemCarveout;
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(ring_configure_comm_carveout, ring_configure_comm_carveout);

TVM_FFI_DLL_EXPORT_TYPED_FUNC(routed_push, routed_push);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(wait_routed_ready, wait_routed_ready);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(publish_consumed, publish_consumed);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(retire_routed, retire_routed);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(receive_scratch, receive_scratch);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(shared_ready_pointer, shared_ready_pointer);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(ready_slots, ready_slots);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(shared_push, shared_push);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(shared_push_kernel, shared_push_kernel);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(shared_retire, shared_retire);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(wait_shared_ready, wait_shared_ready);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(all_gather, all_gather);
