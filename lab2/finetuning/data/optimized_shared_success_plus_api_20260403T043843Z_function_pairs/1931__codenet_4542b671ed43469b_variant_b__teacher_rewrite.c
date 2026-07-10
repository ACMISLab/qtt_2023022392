/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1931
 * Dataset record id: teacher::codenet_4542b671ed43469b_variant_b::grounded_direct_v1
 * sample_id: codenet_4542b671ed43469b_variant_b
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
int count_rect_corner_sum_matches(const int *matrix, int rows, int cols, int target) {
    if (matrix == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    int matches = 0;
    for (int r0 = 0; r0 < rows; ++r0) {
        const int *top = matrix + r0 * cols;
        for (int c0 = 0; c0 < cols; ++c0) {
            for (int r1 = r0; r1 < rows; ++r1) {
                const int *bottom = matrix + r1 * cols;
                for (int c1 = c0; c1 < cols; ++c1) {
                    int corner_sum = top[c0] + top[c1] + bottom[c0] + bottom[c1];
                    if (corner_sum == target) {
                        ++matches;
                    }
                }
            }
        }
    }

    return matches;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_rect_corner_sum_matches(const int *matrix, int rows, int cols, int target)
{
    if (matrix == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    int matches = 0;
    for (int r0 = 0; r0 < rows; ++r0) {
        const int *top = matrix + r0 * cols;
        for (int c0 = 0; c0 < cols; ++c0) {
            int top_c0 = top[c0];
            for (int r1 = r0; r1 < rows; ++r1) {
                const int *bottom = matrix + r1 * cols;
                int base = top_c0 + bottom[c0];
                int c1 = c0;
                size_t vlmax = __riscv_vsetvl_e32m1((size_t)(cols - c1));
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
                vint32m1_t vacc = vzero;

                while (c1 < cols) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c1));
                    vint32m1_t vtop = __riscv_vle32_v_i32m1((const int32_t *)(top + c1), vl);
                    vint32m1_t vbottom = __riscv_vle32_v_i32m1((const int32_t *)(bottom + c1), vl);
                    vint32m1_t vsum = __riscv_vadd_vv_i32m1(vtop, vbottom, vl);
                    vsum = __riscv_vadd_vx_i32m1(vsum, (int32_t)base, vl);

                    vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vsum, target, vl);
                    vint32m1_t vinc = __riscv_vmerge_vxm_i32m1(vzero, 1, meq, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, vinc, vl);

                    c1 += (int)vl;
                }

                vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
                matches += (int)__riscv_vmv_x_s_i32m1_i32(vsum);
            }
        }
    }

    return matches;
}
