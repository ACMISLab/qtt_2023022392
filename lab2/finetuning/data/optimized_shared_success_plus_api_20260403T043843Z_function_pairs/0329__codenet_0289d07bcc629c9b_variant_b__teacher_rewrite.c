/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0329
 * Dataset record id: teacher::codenet_0289d07bcc629c9b_variant_b::grounded_direct_v1
 * sample_id: codenet_0289d07bcc629c9b_variant_b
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
int count_equal_neighborhood_sums(const int *mat_a, const int *mat_b, int rows, int cols, int stride) {
    int matches = 0;
    int r, c, dr, dc;

    if (!mat_a || !mat_b || rows < 3 || cols < 3 || stride < cols) {
        return 0;
    }

    for (r = 1; r < rows - 1; ++r) {
        for (c = 1; c < cols - 1; ++c) {
            int sum_a = 0;
            int sum_b = 0;

            for (dr = -1; dr <= 1; ++dr) {
                int base = (r + dr) * stride + (c - 1);
                for (dc = 0; dc < 3; ++dc) {
                    sum_a += mat_a[base + dc];
                    sum_b += mat_b[base + dc];
                }
            }

            if (sum_a == sum_b) {
                ++matches;
            }
        }
    }

    return matches;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_equal_neighborhood_sums(const int *mat_a, const int *mat_b, int rows, int cols, int stride)
{
    int matches = 0;

    if (!mat_a || !mat_b || rows < 3 || cols < 3 || stride < cols) {
        return 0;
    }

    for (int r = 1; r < rows - 1; ++r) {
        const int *a_prev = mat_a + (r - 1) * stride;
        const int *a_cur = mat_a + r * stride;
        const int *a_next = mat_a + (r + 1) * stride;
        const int *b_prev = mat_b + (r - 1) * stride;
        const int *b_cur = mat_b + r * stride;
        const int *b_next = mat_b + (r + 1) * stride;

        int count = cols - 2;
        for (int i = 0; i < count; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
            int c = 1 + i;

            vint32m1_t ap_l = __riscv_vle32_v_i32m1(a_prev + (c - 1), vl);
            vint32m1_t ap_m = __riscv_vle32_v_i32m1(a_prev + c, vl);
            vint32m1_t ap_r = __riscv_vle32_v_i32m1(a_prev + (c + 1), vl);
            vint32m1_t ac_l = __riscv_vle32_v_i32m1(a_cur + (c - 1), vl);
            vint32m1_t ac_m = __riscv_vle32_v_i32m1(a_cur + c, vl);
            vint32m1_t ac_r = __riscv_vle32_v_i32m1(a_cur + (c + 1), vl);
            vint32m1_t an_l = __riscv_vle32_v_i32m1(a_next + (c - 1), vl);
            vint32m1_t an_m = __riscv_vle32_v_i32m1(a_next + c, vl);
            vint32m1_t an_r = __riscv_vle32_v_i32m1(a_next + (c + 1), vl);

            vint32m1_t bp_l = __riscv_vle32_v_i32m1(b_prev + (c - 1), vl);
            vint32m1_t bp_m = __riscv_vle32_v_i32m1(b_prev + c, vl);
            vint32m1_t bp_r = __riscv_vle32_v_i32m1(b_prev + (c + 1), vl);
            vint32m1_t bc_l = __riscv_vle32_v_i32m1(b_cur + (c - 1), vl);
            vint32m1_t bc_m = __riscv_vle32_v_i32m1(b_cur + c, vl);
            vint32m1_t bc_r = __riscv_vle32_v_i32m1(b_cur + (c + 1), vl);
            vint32m1_t bn_l = __riscv_vle32_v_i32m1(b_next + (c - 1), vl);
            vint32m1_t bn_m = __riscv_vle32_v_i32m1(b_next + c, vl);
            vint32m1_t bn_r = __riscv_vle32_v_i32m1(b_next + (c + 1), vl);

            vint32m1_t sum_a = __riscv_vadd_vv_i32m1(ap_l, ap_m, vl);
            sum_a = __riscv_vadd_vv_i32m1(sum_a, ap_r, vl);
            sum_a = __riscv_vadd_vv_i32m1(sum_a, ac_l, vl);
            sum_a = __riscv_vadd_vv_i32m1(sum_a, ac_m, vl);
            sum_a = __riscv_vadd_vv_i32m1(sum_a, ac_r, vl);
            sum_a = __riscv_vadd_vv_i32m1(sum_a, an_l, vl);
            sum_a = __riscv_vadd_vv_i32m1(sum_a, an_m, vl);
            sum_a = __riscv_vadd_vv_i32m1(sum_a, an_r, vl);

            vint32m1_t sum_b = __riscv_vadd_vv_i32m1(bp_l, bp_m, vl);
            sum_b = __riscv_vadd_vv_i32m1(sum_b, bp_r, vl);
            sum_b = __riscv_vadd_vv_i32m1(sum_b, bc_l, vl);
            sum_b = __riscv_vadd_vv_i32m1(sum_b, bc_m, vl);
            sum_b = __riscv_vadd_vv_i32m1(sum_b, bc_r, vl);
            sum_b = __riscv_vadd_vv_i32m1(sum_b, bn_l, vl);
            sum_b = __riscv_vadd_vv_i32m1(sum_b, bn_m, vl);
            sum_b = __riscv_vadd_vv_i32m1(sum_b, bn_r, vl);

            vbool32_t m_eq = __riscv_vmseq_vv_i32m1_b32(sum_a, sum_b, vl);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
            vint32m1_t v_cnt = __riscv_vmerge_vvm_i32m1(vzero, vone, m_eq, vl);
            vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(v_cnt, vzero, vl);
            int cnt = 0;
            __riscv_vse32_v_i32m1(&cnt, red, 1);
            matches += cnt;

            i += (int)vl;
        }
    }

    return matches;
}
