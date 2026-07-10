/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3253
 * Dataset record id: teacher::codenet_7aff26282a96bb67_variant_b::grounded_direct_v1
 * sample_id: codenet_7aff26282a96bb67_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int accumulate_budgeted_neighborhoods(const int *matrix, int rows, int cols, int min_level, int steps, int budget, int *scores) {
    if (matrix == 0 || scores == 0 || rows < 3 || cols < 3 || steps <= 0) {
        return 0;
    }

    int start_level = min_level;
    if (start_level < 0) start_level = 0;
    if (start_level > 9) start_level = 9;

    int interior_cols = cols - 2;
    int positive_count = 0;

    for (int r = 1; r < rows - 1; ++r) {
        for (int c = 1; c < cols - 1; ++c) {
            int remaining = budget;
            int next_level = start_level;
            int sum = 0;

            for (int step = 0; step < steps && remaining > 0; ++step) {
                int advanced = 0;

                for (int level = next_level; level < 10 && remaining > 0; ++level) {
                    int dr = (step + level) % 3 - 1;
                    int dc = (step * 2 + level) % 3 - 1;
                    int value = matrix[(r + dr) * cols + (c + dc)];
                    int penalty = value % 4;
                    if (penalty < 0) {
                        penalty = -penalty;
                    }

                    int cost = level + penalty;
                    if (remaining - cost >= 0) {
                        remaining -= cost;
                        sum += value;
                        next_level = level + 1;
                        advanced = 1;
                        break;
                    }
                }

                if (!advanced) {
                    break;
                }
            }

            scores[(r - 1) * interior_cols + (c - 1)] = sum;
            if (sum > 0) {
                ++positive_count;
            }
        }
    }

    return positive_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_budgeted_neighborhoods(const int *matrix, int rows, int cols, int min_level, int steps,
                                      int budget, int *scores)
{
    if (matrix == 0 || scores == 0 || rows < 3 || cols < 3 || steps <= 0) {
        return 0;
    }

    int start_level = min_level;
    if (start_level < 0) start_level = 0;
    if (start_level > 9) start_level = 9;

    int interior_cols = cols - 2;
    int positive_count = 0;

    for (int r = 1; r < rows - 1; ++r) {
        int out_row_base = (r - 1) * interior_cols;
        int c = 1;

        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

            vint32m1_t v_sum = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t v_remaining = __riscv_vmv_v_x_i32m1(budget, vl);
            vint32m1_t v_next_level = __riscv_vmv_v_x_i32m1(start_level, vl);
            vint32m1_t v_zero = __riscv_vmv_v_x_i32m1(0, vl);

            for (int step = 0; step < steps; ++step) {
                vbool32_t m_run = __riscv_vmsgt_vx_i32m1_b32(v_remaining, 0, vl);
                if (__riscv_vcpop_m_b32(m_run, vl) == 0) {
                    break;
                }

                vbool32_t m_advanced = __riscv_vmseq_vx_i32m1_b32(v_zero, 1, vl);

                for (int level = 0; level < 10; ++level) {
                    vbool32_t m_level_ok = __riscv_vmsle_vx_i32m1_b32(v_next_level, level, vl);
                    vbool32_t m_try =
                        __riscv_vmand_mm_b32(m_run, __riscv_vmnot_m_b32(m_advanced, vl), vl);
                    m_try = __riscv_vmand_mm_b32(m_try, m_level_ok, vl);
                    if (__riscv_vcpop_m_b32(m_try, vl) == 0) {
                        continue;
                    }

                    int dr = (step + level) % 3 - 1;
                    int dc = (step * 2 + level) % 3 - 1;
                    const int *base = matrix + (r + dr) * cols + (c + dc);

                    vint32m1_t v_val = __riscv_vle32_v_i32m1((const int32_t *)base, vl);

                    vint32m1_t v_sign = __riscv_vsra_vx_i32m1(v_val, 31, vl);
                    vint32m1_t v_bias = __riscv_vand_vx_i32m1(v_sign, 3, vl);
                    vint32m1_t v_q = __riscv_vsra_vx_i32m1(__riscv_vadd_vv_i32m1(v_val, v_bias, vl),
                                                          2, vl);
                    vint32m1_t v_rem =
                        __riscv_vsub_vv_i32m1(v_val, __riscv_vsll_vx_i32m1(v_q, 2, vl), vl);
                    vbool32_t m_rem_neg = __riscv_vmslt_vx_i32m1_b32(v_rem, 0, vl);
                    vint32m1_t v_abs_rem =
                        __riscv_vmerge_vvm_i32m1(v_rem, __riscv_vneg_v_i32m1(v_rem, vl), m_rem_neg, vl);

                    vint32m1_t v_cost = __riscv_vadd_vx_i32m1(v_abs_rem, level, vl);
                    vint32m1_t v_diff = __riscv_vsub_vv_i32m1(v_remaining, v_cost, vl);

                    vbool32_t m_aff = __riscv_vmnot_m_b32(__riscv_vmslt_vx_i32m1_b32(v_diff, 0, vl), vl);
                    vbool32_t m_accept = __riscv_vmand_mm_b32(m_try, m_aff, vl);
                    if (__riscv_vcpop_m_b32(m_accept, vl) == 0) {
                        continue;
                    }

                    v_remaining = __riscv_vmerge_vvm_i32m1(v_remaining, v_diff, m_accept, vl);

                    vint32m1_t v_sum_new = __riscv_vadd_vv_i32m1(v_sum, v_val, vl);
                    v_sum = __riscv_vmerge_vvm_i32m1(v_sum, v_sum_new, m_accept, vl);

                    vint32m1_t v_lvl1 = __riscv_vmv_v_x_i32m1(level + 1, vl);
                    v_next_level = __riscv_vmerge_vvm_i32m1(v_next_level, v_lvl1, m_accept, vl);

                    m_advanced = __riscv_vmor_mm_b32(m_advanced, m_accept, vl);
                }

                vbool32_t m_fail =
                    __riscv_vmand_mm_b32(m_run, __riscv_vmnot_m_b32(m_advanced, vl), vl);
                v_remaining = __riscv_vmerge_vvm_i32m1(v_remaining, v_zero, m_fail, vl);
            }

            __riscv_vse32_v_i32m1((int32_t *)(scores + out_row_base + (c - 1)), v_sum, vl);

            vbool32_t m_pos = __riscv_vmsgt_vx_i32m1_b32(v_sum, 0, vl);
            positive_count += (int)__riscv_vcpop_m_b32(m_pos, vl);

            c += (int)vl;
        }
    }

    return positive_count;
}
