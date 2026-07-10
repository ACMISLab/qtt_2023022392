/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5639
 * Dataset record id: teacher::codenet_e416e51616a310cd_variant_b::grounded_direct_v1
 * sample_id: codenet_e416e51616a310cd_variant_b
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
int smooth_matrix_until_stable(int *matrix, int rows, int cols, int max_passes)
{
    if (matrix == 0 || rows < 3 || cols < 3 || max_passes <= 0) {
        return 0;
    }

    int passes = 0;
    for (int pass = 0; pass < max_passes; ++pass) {
        int changed = 0;
        for (int r = 1; r < rows - 1; ++r) {
            int base = r * cols;
            for (int c = 1; c < cols - 1; ++c) {
                int idx = base + c;
                int neighbor_sum = matrix[idx - cols] + matrix[idx + cols]
                                 + matrix[idx - 1] + matrix[idx + 1];
                int target = (neighbor_sum + 2) / 4;
                int v = matrix[idx];

                if (v > target + 1) {
                    matrix[idx] = v - 1;
                    changed = 1;
                } else if (v + 1 < target) {
                    matrix[idx] = v + 1;
                    changed = 1;
                }
            }
        }
        ++passes;
        if (!changed) {
            break;
        }
    }

    return passes;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int smooth_matrix_until_stable(int *matrix, int rows, int cols, int max_passes)
{
    if (matrix == 0 || rows < 3 || cols < 3 || max_passes <= 0) {
        return 0;
    }

    int32_t *mat = (int32_t *)(void *)matrix;
    int passes = 0;

    for (int pass = 0; pass < max_passes; ++pass) {
        int changed = 0;

        for (int r = 1; r < rows - 1; ++r) {
            int base = r * cols;
            int c = 1;
            int32_t left0 = mat[base + 0];

            while (c < cols - 1) {
                size_t remaining = (size_t)((cols - 1) - c);
                size_t vl = __riscv_vsetvl_e32m1(remaining);

                const int32_t *up_ptr = mat + (r - 1) * cols + c;
                const int32_t *down_ptr = mat + (r + 1) * cols + c;
                int32_t *cur_ptr = mat + base + c;
                const int32_t *right_ptr = mat + base + c + 1;

                vint32m1_t v_up = __riscv_vle32_v_i32m1(up_ptr, vl);
                vint32m1_t v_down = __riscv_vle32_v_i32m1(down_ptr, vl);
                vint32m1_t v_cur_old = __riscv_vle32_v_i32m1(cur_ptr, vl);
                vint32m1_t v_right = __riscv_vle32_v_i32m1(right_ptr, vl);

                vint32m1_t v_cur = v_cur_old;
                const vint32m1_t v_base = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(v_up, v_down, vl),
                                                               v_right, vl);

                vuint32m1_t v_idx = __riscv_vid_v_u32m1(vl);

                for (size_t lane = 0; lane < vl; ++lane) {
                    vbool32_t m_lane = __riscv_vmseq_vx_u32m1_b32(v_idx, (uint32_t)lane, vl);

                    vint32m1_t v_left = __riscv_vslide1up_vx_i32m1(v_cur, left0, vl);

                    vint32m1_t v_sum = __riscv_vadd_vv_i32m1(v_base, v_left, vl);

                    vint32m1_t v_tmp = __riscv_vadd_vx_i32m1(v_sum, 2, vl);
                    vint32m1_t v_sign = __riscv_vsra_vx_i32m1(v_tmp, 31, vl);
                    vint32m1_t v_bias = __riscv_vand_vx_i32m1(v_sign, 3, vl);
                    vint32m1_t v_adj = __riscv_vadd_vv_i32m1(v_tmp, v_bias, vl);
                    vint32m1_t v_target = __riscv_vsra_vx_i32m1(v_adj, 2, vl);

                    vint32m1_t v_target_p1 = __riscv_vadd_vx_i32m1(v_target, 1, vl);
                    vbool32_t m_dec = __riscv_vmsgt_vv_i32m1_b32(v_cur, v_target_p1, vl);

                    vint32m1_t v_cur_p1 = __riscv_vadd_vx_i32m1(v_cur, 1, vl);
                    vbool32_t m_inc = __riscv_vmslt_vv_i32m1_b32(v_cur_p1, v_target, vl);

                    vbool32_t m_not_dec = __riscv_vmnot_m_b32(m_dec, vl);
                    vbool32_t m_inc_only = __riscv_vmand_mm_b32(m_inc, m_not_dec, vl);

                    vbool32_t m_dec_lane = __riscv_vmand_mm_b32(m_dec, m_lane, vl);
                    vbool32_t m_inc_lane = __riscv_vmand_mm_b32(m_inc_only, m_lane, vl);

                    vint32m1_t v_dec = __riscv_vadd_vx_i32m1(v_cur, -1, vl);
                    vint32m1_t v_after_dec = __riscv_vmerge_vvm_i32m1(v_cur, v_dec, m_dec_lane, vl);
                    v_cur = __riscv_vmerge_vvm_i32m1(v_after_dec, v_cur_p1, m_inc_lane, vl);
                }

                __riscv_vse32_v_i32m1(cur_ptr, v_cur, vl);

                vbool32_t m_diff = __riscv_vmsne_vv_i32m1_b32(v_cur, v_cur_old, vl);
                if (__riscv_vcpop_m_b32(m_diff, vl) != 0) {
                    changed = 1;
                }

                left0 = mat[base + (c + (int)vl - 1)];
                c += (int)vl;
            }
        }

        ++passes;
        if (!changed) {
            break;
        }
    }

    return passes;
}
