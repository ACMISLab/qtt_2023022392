/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0588
 * Dataset record id: teacher::codenet_229b1a53fa54e2f3_variant_a::minimal_main_loop_v1
 * sample_id: codenet_229b1a53fa54e2f3_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
 * profile_bucket: vec1d_int
 *
 * The scalar implementation is kept in a disabled block so this file
 * can still be opened or compiled with only the active RVV function visible.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <math.h>
#include <riscv_vector.h>

/* ===== Scalar function from the prompt ===== */
#if 0
int stride_window_reduce_lower_bound(const int *arr, int n, int target, int stride, long long *reduction) {
    if (arr == 0 || reduction == 0 || n <= 0) {
        return -1;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int low = 0;
    int high = n;
    while (low < high) {
        int mid = low + (high - low) / 2;
        if (arr[mid] < target) {
            low = mid + 1;
        } else {
            high = mid;
        }
    }

    int boundary = low;
    long long acc = 0;
    long long pos = (boundary < n) ? boundary : 0;
    int k = 0;

    while (k < n) {
        int idx = (int)pos;
        int v = arr[idx];

        if (v >= target) {
            acc += (long long)(k + 1) * (v - target);
        } else {
            acc -= (long long)(k + 1) * (target - v);
        }

        if ((idx & 1) == 0) {
            acc += arr[(idx + n - 1) % n];
        } else {
            acc -= arr[(idx + 1) % n];
        }

        pos += stride;
        pos %= n;
        k++;
    }

    *reduction = acc;
    return (boundary < n) ? boundary : -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_window_reduce_lower_bound(const int *arr, int n, int target, int stride, long long *reduction)
{
    if (arr == 0 || reduction == 0 || n <= 0) {
        return -1;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int low = 0;
    int high = n;
    while (low < high) {
        int mid = low + (high - low) / 2;
        if (arr[mid] < target) {
            low = mid + 1;
        } else {
            high = mid;
        }
    }

    int boundary = low;
    uint32_t stride_mod = (uint32_t)stride % (uint32_t)n;
    uint32_t pos = (boundary < n) ? (uint32_t)boundary : 0u;

    size_t vlmax = __riscv_vsetvl_e64m1((size_t)n);
    vint64m1_t vacc = __riscv_vmv_v_x_i64m1(0, vlmax);

    int k = 0;
    while (k < n) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - k));

        vuint64m1_t vid = __riscv_vid_v_u64m1(vl);
        vuint64m1_t vpos64 = __riscv_vmul_vx_u64m1(vid, (uint64_t)stride_mod, vl);
        vpos64 = __riscv_vadd_vx_u64m1(vpos64, (uint64_t)pos, vl);
        vuint64m1_t vidx64 = __riscv_vremu_vx_u64m1(vpos64, (uint64_t)n, vl);

        vuint64m1_t vparity64 = __riscv_vand_vx_u64m1(vidx64, 1ULL, vl);
        vuint64m1_t vdelta64 = __riscv_vsll_vx_u64m1(vparity64, 1, vl);
        vdelta64 = __riscv_vsub_vx_u64m1(vdelta64, 1ULL, vl);
        vuint64m1_t vneigh_idx64 = __riscv_vadd_vv_u64m1(vidx64, vdelta64, vl);
        vneigh_idx64 = __riscv_vadd_vx_u64m1(vneigh_idx64, (uint64_t)n, vl);
        vneigh_idx64 = __riscv_vremu_vx_u64m1(vneigh_idx64, (uint64_t)n, vl);

        vuint64m1_t vidx_bytes64 = __riscv_vsll_vx_u64m1(vidx64, 2, vl);
        vuint64m1_t vneigh_bytes64 = __riscv_vsll_vx_u64m1(vneigh_idx64, 2, vl);

        __riscv_vsetvl_e32mf2(vl);
        vint32mf2_t vv = __riscv_vluxei64_v_i32mf2(arr, vidx_bytes64, vl);
        vint32mf2_t vneigh = __riscv_vluxei64_v_i32mf2(arr, vneigh_bytes64, vl);

        vint32mf2_t vdiff = __riscv_vsub_vx_i32mf2(vv, target, vl);
        vuint32mf2_t vid32 = __riscv_vid_v_u32mf2(vl);
        vuint32mf2_t vk_u = __riscv_vadd_vx_u32mf2(vid32, (uint32_t)(k + 1), vl);
        vint32mf2_t vk = __riscv_vreinterpret_v_u32mf2_i32mf2(vk_u);

        vint64m1_t vterm1 = __riscv_vwmul_vv_i64m1(vdiff, vk, vl);
        vint64m1_t vneigh64 = __riscv_vsext_vf2_i64m1(vneigh, vl);

        __riscv_vsetvl_e64m1(vl);
        vint64m1_t vparity_s64 = __riscv_vreinterpret_v_u64m1_i64m1(vparity64);
        vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, vl);
        vint64m1_t vsign64 = __riscv_vsub_vv_i64m1(vzero64, vparity_s64, vl);
        vint64m1_t vneigh_x64 = __riscv_vxor_vv_i64m1(vneigh64, vsign64, vl);
        vint64m1_t vneigh_signed64 = __riscv_vsub_vv_i64m1(vneigh_x64, vsign64, vl);
        vint64m1_t vterm = __riscv_vadd_vv_i64m1(vterm1, vneigh_signed64, vl);
        vacc = __riscv_vadd_vv_i64m1(vacc, vterm, vl);

        k += (int)vl;
        pos = (uint32_t)(((uint64_t)pos + (uint64_t)stride_mod * (uint64_t)vl) % (uint64_t)n);
    }

    __riscv_vsetvl_e64m1(vlmax);
    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vlmax);
    vint64m1_t vsum = __riscv_vredsum_vs_i64m1_i64m1(vacc, vzero, vlmax);

    int64_t out[1];
    size_t vl1 = __riscv_vsetvl_e64m1(1);
    __riscv_vse64_v_i64m1(out, vsum, vl1);
    *reduction = (long long)out[0];

    return (boundary < n) ? boundary : -1;
}
