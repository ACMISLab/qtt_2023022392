/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0453
 * Dataset record id: teacher::codenet_0ab0fd585862cf5b_variant_a::grounded_direct_v1
 * sample_id: codenet_0ab0fd585862cf5b_variant_a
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
int strided_binomial_filter_sum(const int *data, int n, int stride, int order, int clamp) {
    if (data == 0 || n <= 0 || stride <= 0 || order < 0 || order > 31 || clamp < 0) {
        return 0;
    }

    int coeff[32];
    for (int i = 0; i <= order; ++i) {
        coeff[i] = 0;
    }
    coeff[0] = 1;

    for (int row = 1; row <= order; ++row) {
        for (int col = row; col > 0; --col) {
            coeff[col] = coeff[col] + coeff[col - 1];
        }
    }

    int total = 0;
    for (int i = 0; i < n; ++i) {
        int base = i * stride;
        int conv = 0;

        for (int k = 0; k <= order; ++k) {
            int idx = base - k * stride;
            if (idx < 0) {
                break;
            }
            conv += data[idx] * coeff[k];
        }

        if (conv > clamp) {
            conv = clamp;
        } else if (conv < -clamp) {
            conv = -clamp;
        }

        if ((i % 3) == 0) {
            total += conv;
        } else if (conv > 0) {
            total += conv / 2;
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int strided_binomial_filter_sum(const int *data, int n, int stride, int order, int clamp)
{
    if (data == 0 || n <= 0 || stride <= 0 || order < 0 || order > 31 || clamp < 0) {
        return 0;
    }

    int coeff[32];
    for (int i = 0; i <= order; ++i) {
        coeff[i] = 0;
    }
    coeff[0] = 1;

    for (int row = 1; row <= order; ++row) {
        for (int col = row; col > 0; --col) {
            coeff[col] = coeff[col] + coeff[col - 1];
        }
    }

    long long total = 0;
    const int neg_clamp = -clamp;
    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    // Scalar warmup for i < order where the tap count varies.
    for (int i = 0; i < n && i < order; ++i) {
        int conv = 0;
        const int base = i * stride;
        for (int k = 0; k <= i; ++k) {
            conv += data[base - k * stride] * coeff[k];
        }

        if (conv > clamp) {
            conv = clamp;
        } else if (conv < neg_clamp) {
            conv = neg_clamp;
        }

        if ((i % 3) == 0) {
            total += conv;
        } else if (conv > 0) {
            total += conv / 2;
        }
    }

    // Vector path: i >= order implies a fixed tap count (k=0..order) and valid indices.
    for (int i = order; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vconv = __riscv_vmv_v_x_i32m1(0, vl);

        for (int k = 0; k <= order; ++k) {
            int ck = coeff[k];
            const int32_t *base = (const int32_t *)(data + (ptrdiff_t)(i - k) * (ptrdiff_t)stride);
            vint32m1_t vtap = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
            vconv = __riscv_vadd_vv_i32m1(vconv, __riscv_vmul_vx_i32m1(vtap, ck, vl), vl);
        }

        vbool32_t m_hi = __riscv_vmsgt_vx_i32m1_b32(vconv, clamp, vl);
        vconv = __riscv_vmerge_vvm_i32m1(vconv, __riscv_vmv_v_x_i32m1(clamp, vl), m_hi, vl);
        vbool32_t m_lo = __riscv_vmslt_vx_i32m1_b32(vconv, neg_clamp, vl);
        vconv = __riscv_vmerge_vvm_i32m1(vconv, __riscv_vmv_v_x_i32m1(neg_clamp, vl), m_lo, vl);

        vuint32m1_t vidx = __riscv_vid_v_u32m1(vl);
        vidx = __riscv_vadd_vx_u32m1(vidx, (uint32_t)i, vl);
        vuint32m1_t vrem3 = __riscv_vremu_vx_u32m1(vidx, 3u, vl);
        vbool32_t m_mod0 = __riscv_vmseq_vx_u32m1_b32(vrem3, 0u, vl);
        vbool32_t m_pos = __riscv_vmsgt_vx_i32m1_b32(vconv, 0, vl);
        vbool32_t m_half = __riscv_vmandn_mm_b32(m_pos, m_mod0, vl);

        vint32m1_t v_zero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t v_halfv = __riscv_vsra_vx_i32m1(vconv, 1, vl);
        vint32m1_t v_contrib = __riscv_vmerge_vvm_i32m1(v_zero, v_halfv, m_half, vl);
        v_contrib = __riscv_vmerge_vvm_i32m1(v_contrib, vconv, m_mod0, vl);

        vint64m2_t v_contrib64 = __riscv_vwadd_vx_i64m2(v_contrib, 0, vl);
        vint64m1_t v_zero64 = __riscv_vmv_v_x_i64m1(0, 1);
        vint64m1_t v_sum = __riscv_vredsum_vs_i64m2_i64m1(v_contrib64, v_zero64, vl);
        total += __riscv_vmv_x_s_i64m1_i64(v_sum);

        i += (int)vl;
    }

    return (int)total;
}
