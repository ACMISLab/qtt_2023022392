/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3151
 * Dataset record id: teacher::codenet_7797585210ad0b67_variant_a::grounded_direct_v1
 * sample_id: codenet_7797585210ad0b67_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int remap_stride_window_sum(int *arr, int n, int stride, int low, int high, int shift) {
    if (arr == 0 || n <= 0 || stride <= 0 || low > high) {
        return 0;
    }

    int range = high - low + 1;
    int pivot = low + (high - low) / 2;
    int sum = 0;

    for (int i = 0, k = 0; i < n; i += stride, ++k) {
        int v = arr[i];

        if (v >= low && v <= high) {
            int offset = (v - low + shift) % range;
            if (offset < 0) {
                offset += range;
            }
            v = low + offset;
        } else if (v > high) {
            v = high - ((v - high) % range);
        } else {
            v = low + ((low - v) % range);
        }

        arr[i] = v;

        if (v >= pivot) {
            sum += (k & 1) ? (v / 2) : v;
        } else {
            sum -= (k & 1) ? v : (v / 2);
        }
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int remap_stride_window_sum(int *arr, int n, int stride, int low, int high, int shift)
{
    if (arr == 0 || n <= 0 || stride <= 0 || low > high) {
        return 0;
    }

    int range = high - low + 1;
    int pivot = low + (high - low) / 2;

    int count = (int)(((long long)n + (long long)stride - 1LL) / (long long)stride);
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    int k = 0;
    for (; k + (int)vlmax <= count; k += (int)vlmax) {
        size_t vl = vlmax;
        int *base = arr + (ptrdiff_t)k * stride;

        vint32m1_t vv = __riscv_vlse32_v_i32m1(base, byte_stride, vl);

        vbool32_t m_ge_low = __riscv_vmsge_vx_i32m1_b32(vv, low, vl);
        vbool32_t m_le_high = __riscv_vmsle_vx_i32m1_b32(vv, high, vl);
        vbool32_t m_in_range = __riscv_vmand_mm_b32(m_ge_low, m_le_high, vl);
        vbool32_t m_gt_high = __riscv_vmsgt_vx_i32m1_b32(vv, high, vl);

        vint32m1_t vlow = __riscv_vmv_v_x_i32m1(low, vl);
        vint32m1_t vhigh = __riscv_vmv_v_x_i32m1(high, vl);

        vint32m1_t off = __riscv_vsub_vx_i32m1(vv, low, vl);
        off = __riscv_vadd_vx_i32m1(off, shift, vl);
        off = __riscv_vrem_vx_i32m1(off, range, vl);
        vbool32_t m_off_neg = __riscv_vmslt_vx_i32m1_b32(off, 0, vl);
        vint32m1_t off_plus = __riscv_vadd_vx_i32m1(off, range, vl);
        off = __riscv_vmerge_vvm_i32m1(off, off_plus, m_off_neg, vl);
        vint32m1_t new_in = __riscv_vadd_vx_i32m1(off, low, vl);

        vint32m1_t t2 = __riscv_vsub_vx_i32m1(vv, high, vl);
        vint32m1_t r2 = __riscv_vrem_vx_i32m1(t2, range, vl);
        vint32m1_t new_gt = __riscv_vsub_vv_i32m1(vhigh, r2, vl);

        vint32m1_t t3 = __riscv_vsub_vv_i32m1(vlow, vv, vl);
        vint32m1_t r3 = __riscv_vrem_vx_i32m1(t3, range, vl);
        vint32m1_t new_lt = __riscv_vadd_vx_i32m1(r3, low, vl);

        vint32m1_t vnew = new_lt;
        vnew = __riscv_vmerge_vvm_i32m1(vnew, new_gt, m_gt_high, vl);
        vnew = __riscv_vmerge_vvm_i32m1(vnew, new_in, m_in_range, vl);

        __riscv_vsse32_v_i32m1(base, byte_stride, vnew, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vk = __riscv_vadd_vx_u32m1(vid, (uint32_t)k, vl);
        vuint32m1_t vodd = __riscv_vand_vx_u32m1(vk, 1u, vl);
        vbool32_t m_odd = __riscv_vmsne_vx_u32m1_b32(vodd, 0u, vl);

        vint32m1_t vdiv2 = __riscv_vdiv_vx_i32m1(vnew, 2, vl);
        vint32m1_t val_hi = __riscv_vmerge_vvm_i32m1(vnew, vdiv2, m_odd, vl);
        vint32m1_t val_lo = __riscv_vmerge_vvm_i32m1(vdiv2, vnew, m_odd, vl);
        vint32m1_t neg_lo = __riscv_vmul_vx_i32m1(val_lo, -1, vl);

        vbool32_t m_ge_pivot = __riscv_vmsge_vx_i32m1_b32(vnew, pivot, vl);
        vint32m1_t contrib = __riscv_vmerge_vvm_i32m1(neg_lo, val_hi, m_ge_pivot, vl);

        vsum = __riscv_vadd_vv_i32m1(vsum, contrib, vl);
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
    int sum = __riscv_vmv_x_s_i32m1_i32(red);

    for (; k < count; ++k) {
        ptrdiff_t idx = (ptrdiff_t)k * (ptrdiff_t)stride;
        int v = arr[idx];

        if (v >= low && v <= high) {
            int offset = (v - low + shift) % range;
            if (offset < 0) {
                offset += range;
            }
            v = low + offset;
        } else if (v > high) {
            v = high - ((v - high) % range);
        } else {
            v = low + ((low - v) % range);
        }

        arr[idx] = v;

        if (v >= pivot) {
            sum += (k & 1) ? (v / 2) : v;
        } else {
            sum -= (k & 1) ? v : (v / 2);
        }
    }

    return sum;
}
