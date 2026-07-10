/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3817
 * Dataset record id: teacher::codenet_92557836d29fafb8_variant_a::grounded_direct_v1
 * sample_id: codenet_92557836d29fafb8_variant_a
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
int longest_common_segment_strided(const int *a, int n, int stride_a,
                                   const int *b, int m, int stride_b,
                                   int *dp_row) {
    if (!a || !b || !dp_row || n <= 0 || m <= 0 || stride_a <= 0 || stride_b <= 0) {
        return 0;
    }

    for (int j = 0; j <= m; ++j) {
        dp_row[j] = 0;
    }

    int best_len = 0;
    for (int i = 1; i <= n; ++i) {
        int prev_diag = 0;
        int va = a[(i - 1) * stride_a];

        for (int j = 1; j <= m; ++j) {
            int old_dp = dp_row[j];
            int vb = b[(j - 1) * stride_b];

            if (va == vb) {
                int cur = prev_diag + 1;
                dp_row[j] = cur;
                if (cur > best_len) {
                    best_len = cur;
                }
            } else {
                dp_row[j] = 0;
            }

            prev_diag = old_dp;
        }
    }

    return best_len;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int longest_common_segment_strided(const int *a,
                                   int n,
                                   int stride_a,
                                   const int *b,
                                   int m,
                                   int stride_b,
                                   int *dp_row)
{
    if (!a || !b || !dp_row || n <= 0 || m <= 0 || stride_a <= 0 || stride_b <= 0) {
        return 0;
    }

    for (int j = 0; j <= m; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(m + 1 - j));
        __riscv_vse32_v_i32m1(dp_row + j, __riscv_vmv_v_x_i32m1(0, vl), vl);
        j += (int)vl;
    }

    const ptrdiff_t byte_stride_b = (ptrdiff_t)stride_b * (ptrdiff_t)sizeof(int);
    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)m);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    int best_len = 0;
    for (int i = 1; i <= n; ++i) {
        const int32_t va = (int32_t)a[(i - 1) * stride_a];

        vint32m1_t vmax_row = vzero;
        for (int j = m; j > 0; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)j);
            int start = j - (int)vl + 1;

            const vint32m1_t vb_vec =
                __riscv_vlse32_v_i32m1(b + (ptrdiff_t)(start - 1) * stride_b, byte_stride_b, vl);
            const vint32m1_t prev_vec = __riscv_vle32_v_i32m1(dp_row + (start - 1), vl);
            const vint32m1_t cand_vec = __riscv_vadd_vx_i32m1(prev_vec, 1, vl);

            const vbool32_t m_eq = __riscv_vmseq_vx_i32m1_b32(vb_vec, va, vl);
            const vbool32_t m_ne = __riscv_vmnot_m_b32(m_eq, vl);
            const vint32m1_t out_vec = __riscv_vmerge_vxm_i32m1(cand_vec, 0, m_ne, vl);

            __riscv_vse32_v_i32m1(dp_row + start, out_vec, vl);
            vmax_row = __riscv_vmax_vv_i32m1(vmax_row, out_vec, vl);

            j -= (int)vl;
        }

        const vint32m1_t vred = __riscv_vredmax_vs_i32m1_i32m1(vmax_row, vzero, vlmax);
        const int row_best = (int)__riscv_vmv_x_s_i32m1_i32(vred);
        if (row_best > best_len) {
            best_len = row_best;
        }
    }

    return best_len;
}
