/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6510
 * Dataset record id: teacher::codenet_1b21ab8ca770a280_variant_b::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_1b21ab8ca770a280_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
 * profile_bucket: mat2d_int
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
int find_max_3x3_patch_center(const int *matrix, int rows, int cols, int stride, int *best_sum)
{
    if (matrix == 0 || rows < 3 || cols < 3 || stride < cols) {
        if (best_sum) {
            *best_sum = 0;
        }
        return -1;
    }

    int best_idx = -1;
    long best_value = 0;
    int has_best = 0;

    for (int r = 1; r < rows - 1; ++r) {
        for (int c = 1; c < cols - 1; ++c) {
            long acc = 0;
            for (int rr = r - 1; rr <= r + 1; ++rr) {
                const int *p = matrix + rr * stride + (c - 1);
                acc += (long)p[0] + p[1] + p[2];
            }

            int idx = r * stride + c;
            if (!has_best || acc > best_value || (acc == best_value && idx < best_idx)) {
                best_value = acc;
                best_idx = idx;
                has_best = 1;
            }
        }
    }

    if (best_sum) {
        *best_sum = (int)best_value;
    }
    return best_idx;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_max_3x3_patch_center(const int *matrix, int rows, int cols, int stride, int *best_sum)
{
    if (matrix == 0 || rows < 3 || cols < 3 || stride < cols) {
        if (best_sum) {
            *best_sum = 0;
        }
        return -1;
    }

    int interior = cols - 2;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)interior);
    vint64m2_t vbest_val = __riscv_vmv_v_x_i64m2((-9223372036854775807LL - 1LL), vlmax);
    vint32m1_t vbest_idx = __riscv_vmv_v_x_i32m1(0x7fffffff, vlmax);

    for (int r = 1; r < rows - 1; ++r) {
        const int *row0 = matrix + (r - 1) * stride;
        const int *row1 = matrix + r * stride;
        const int *row2 = matrix + (r + 1) * stride;
        int row_base_idx = r * stride;

        for (int c0 = 0; c0 < interior; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(interior - c0));
            int c = c0 + 1;

            vint32m1_t v00 = __riscv_vle32_v_i32m1(row0 + (c - 1), vl);
            vint32m1_t v01 = __riscv_vle32_v_i32m1(row0 + c, vl);
            vint32m1_t v02 = __riscv_vle32_v_i32m1(row0 + (c + 1), vl);
            vint32m1_t v10 = __riscv_vle32_v_i32m1(row1 + (c - 1), vl);
            vint32m1_t v11 = __riscv_vle32_v_i32m1(row1 + c, vl);
            vint32m1_t v12 = __riscv_vle32_v_i32m1(row1 + (c + 1), vl);
            vint32m1_t v20 = __riscv_vle32_v_i32m1(row2 + (c - 1), vl);
            vint32m1_t v21 = __riscv_vle32_v_i32m1(row2 + c, vl);
            vint32m1_t v22 = __riscv_vle32_v_i32m1(row2 + (c + 1), vl);

            vint32m1_t s0 = __riscv_vadd_vv_i32m1(v00, v01, vl);
            s0 = __riscv_vadd_vv_i32m1(s0, v02, vl);
            vint32m1_t s1 = __riscv_vadd_vv_i32m1(v10, v11, vl);
            s1 = __riscv_vadd_vv_i32m1(s1, v12, vl);
            vint32m1_t s2 = __riscv_vadd_vv_i32m1(v20, v21, vl);
            s2 = __riscv_vadd_vv_i32m1(s2, v22, vl);

            vint64m2_t acc = __riscv_vsext_vf2_i64m2(s0, vl);
            acc = __riscv_vadd_vv_i64m2(acc, __riscv_vsext_vf2_i64m2(s1, vl), vl);
            acc = __riscv_vadd_vv_i64m2(acc, __riscv_vsext_vf2_i64m2(s2, vl), vl);

            vuint32m1_t vid_u = __riscv_vid_v_u32m1(vl);
            vint32m1_t vid = __riscv_vreinterpret_v_u32m1_i32m1(vid_u);
            vint32m1_t idx = __riscv_vadd_vx_i32m1(vid, row_base_idx + c, vl);

            vbool32_t m_gt = __riscv_vmsgt_vv_i64m2_b32(acc, vbest_val, vl);
            vbool32_t m_eq = __riscv_vmseq_vv_i64m2_b32(acc, vbest_val, vl);
            vbool32_t m_lt = __riscv_vmslt_vv_i32m1_b32(idx, vbest_idx, vl);
            vbool32_t m_upd = __riscv_vmor_mm_b32(m_gt, __riscv_vmand_mm_b32(m_eq, m_lt, vl), vl);
            vbest_val = __riscv_vmerge_vvm_i64m2(vbest_val, acc, m_upd, vl);
            vbest_idx = __riscv_vmerge_vvm_i32m1(vbest_idx, idx, m_upd, vl);

            c0 += (int)vl;
        }
    }

    long long best_value =
        (long long)__riscv_vmv_x_s_i64m1_i64(__riscv_vredmax_vs_i64m2_i64m1(
            vbest_val, __riscv_vmv_v_x_i64m1((-9223372036854775807LL - 1LL), 1), vlmax));
    vbool32_t m_eq = __riscv_vmseq_vx_i64m2_b32(vbest_val, best_value, vlmax);
    const vint32m1_t vbig = __riscv_vmv_v_x_i32m1(0x7fffffff, vlmax);
    vint32m1_t idx_sel = __riscv_vmerge_vvm_i32m1(vbig, vbest_idx, m_eq, vlmax);
    int best_idx = __riscv_vmv_x_s_i32m1_i32(__riscv_vredmin_vs_i32m1_i32m1(idx_sel, vbig, vlmax));

    if (best_sum) {
        *best_sum = (int)best_value;
    }
    return best_idx;
}
