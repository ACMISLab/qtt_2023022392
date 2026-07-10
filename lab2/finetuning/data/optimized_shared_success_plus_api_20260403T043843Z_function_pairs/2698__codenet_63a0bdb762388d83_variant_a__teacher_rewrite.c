/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2698
 * Dataset record id: teacher::codenet_63a0bdb762388d83_variant_a::grounded_direct_v1
 * sample_id: codenet_63a0bdb762388d83_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
long long ranked_clip_stride_reduce(const int *src, int n, int stride, int low_rank, int high_rank, int *scratch, int *out) {
    if (src == 0 || scratch == 0 || out == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    const int *p = src;
    for (int i = 0; i < n; ++i) {
        scratch[i] = *p;
        p += stride;
    }

    for (int i = 1; i < n; ++i) {
        int key = scratch[i];
        int j = i - 1;
        while (j >= 0 && scratch[j] > key) {
            scratch[j + 1] = scratch[j];
            --j;
        }
        scratch[j + 1] = key;
    }

    if (low_rank < 0) low_rank = 0;
    if (high_rank < 0) high_rank = 0;
    if (low_rank >= n) low_rank = n - 1;
    if (high_rank >= n) high_rank = n - 1;
    if (low_rank > high_rank) {
        int t = low_rank;
        low_rank = high_rank;
        high_rank = t;
    }

    int low = scratch[low_rank];
    int high = scratch[high_rank];

    long long acc = 0;
    p = src;
    for (int i = 0; i < n; ++i) {
        int v = *p;
        if (v < low) {
            v = low;
        } else if (v > high) {
            v = high;
        }

        if (i > 0) {
            int prev = out[i - 1];
            if (v < prev && (i % 4) == 0) {
                v = (int)(((long long)v + (long long)prev) / 2);
            } else if (v > prev && (i % 4) == 3) {
                v = (int)(((long long)v + (long long)prev) / 2);
            }
        }

        out[i] = v;
        if ((i & 1) == 0) {
            acc += (long long)v * (i + 1);
        } else {
            acc -= (long long)v * (i + 1);
        }

        p += stride;
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long ranked_clip_stride_reduce(const int *src, int n, int stride, int low_rank, int high_rank, int *scratch, int *out)
{
    if (src == 0 || scratch == 0 || out == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t v = __riscv_vlse32_v_i32m1((const int32_t *)(src + (ptrdiff_t)i * stride), byte_stride, vl);
        __riscv_vse32_v_i32m1((int32_t *)(scratch + i), v, vl);
        i += (int)vl;
    }

    for (int i = 1; i < n; ++i) {
        int key = scratch[i];
        int j = i - 1;
        while (j >= 0 && scratch[j] > key) {
            scratch[j + 1] = scratch[j];
            --j;
        }
        scratch[j + 1] = key;
    }

    if (low_rank < 0) low_rank = 0;
    if (high_rank < 0) high_rank = 0;
    if (low_rank >= n) low_rank = n - 1;
    if (high_rank >= n) high_rank = n - 1;
    if (low_rank > high_rank) {
        int t = low_rank;
        low_rank = high_rank;
        high_rank = t;
    }

    int low = scratch[low_rank];
    int high = scratch[high_rank];

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t v = __riscv_vlse32_v_i32m1((const int32_t *)(src + (ptrdiff_t)i * stride), byte_stride, vl);
        vbool32_t mlow = __riscv_vmslt_vx_i32m1_b32(v, low, vl);
        v = __riscv_vmerge_vxm_i32m1(v, low, mlow, vl);
        vbool32_t mhigh = __riscv_vmsgt_vx_i32m1_b32(v, high, vl);
        v = __riscv_vmerge_vxm_i32m1(v, high, mhigh, vl);
        __riscv_vse32_v_i32m1((int32_t *)(out + i), v, vl);
        i += (int)vl;
    }

    for (int i = 0; i < n; ++i) {
        int v = out[i];

        if (i > 0) {
            int prev = out[i - 1];
            if ((v < prev && (i % 4) == 0) || (v > prev && (i % 4) == 3)) {
                v = (int)(((long long)v + (long long)prev) / 2);
            }
        }

        out[i] = v;
    }

    size_t nsz = (size_t)n;
    size_t vlmax = __riscv_vsetvl_e64m2(nsz);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    for (size_t i = 0; i < nsz;) {
        size_t vl = __riscv_vsetvl_e32m1(nsz - i);
        vint32m1_t vout = __riscv_vle32_v_i32m1((const int32_t *)(out + i), vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t idx = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
        vuint32m1_t w_u = __riscv_vadd_vx_u32m1(idx, 1u, vl);
        vuint32m1_t parity = __riscv_vand_vx_u32m1(idx, 1u, vl);
        vbool32_t m_odd = __riscv_vmseq_vx_u32m1_b32(parity, 1u, vl);

        vint32m1_t w = __riscv_vreinterpret_v_u32m1_i32m1(w_u);
        vint32m1_t w_neg = __riscv_vneg_v_i32m1(w, vl);
        vint32m1_t w_signed = __riscv_vmerge_vvm_i32m1(w, w_neg, m_odd, vl);

        vint64m2_t prod = __riscv_vwmul_vv_i64m2(vout, w_signed, vl);
        vacc = __riscv_vadd_vv_i64m2(vacc, prod, vl);
        i += vl;
    }

    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlmax);
    long long acc = (long long)__riscv_vmv_x_s_i64m1_i64(vsum);
    return acc;
}
