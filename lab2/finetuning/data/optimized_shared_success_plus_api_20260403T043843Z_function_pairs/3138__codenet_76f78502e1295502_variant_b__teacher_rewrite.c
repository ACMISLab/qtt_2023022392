/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3138
 * Dataset record id: teacher::codenet_76f78502e1295502_variant_b::grounded_direct_v1
 * sample_id: codenet_76f78502e1295502_variant_b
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
int count_block_pair_sum_hits(const int *matrix, int rows, int cols, int target) {
    if (matrix == 0 || rows < 2 || cols < 2) {
        return 0;
    }

    int hits = 0;
    for (int a = 0; a < rows - 1; ++a) {
        for (int b = 0; b < cols - 1; ++b) {
            int sum1 =
                matrix[a * cols + b] +
                matrix[a * cols + (b + 1)] +
                matrix[(a + 1) * cols + b] +
                matrix[(a + 1) * cols + (b + 1)];

            for (int c = a; c < rows - 1; ++c) {
                int d_start = (c == a) ? b : 0;
                for (int d = d_start; d < cols - 1; ++d) {
                    int sum2 =
                        matrix[c * cols + d] +
                        matrix[c * cols + (d + 1)] +
                        matrix[(c + 1) * cols + d] +
                        matrix[(c + 1) * cols + (d + 1)];

                    if (sum1 + sum2 == target) {
                        ++hits;
                    }
                }
            }
        }
    }

    return hits;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_block_pair_sum_hits(const int *matrix, int rows, int cols, int target)
{
    if (matrix == 0 || rows < 2 || cols < 2) {
        return 0;
    }

    int hits = 0;

    for (int a = 0; a < rows - 1; ++a) {
        int a0 = a * cols;
        int a1 = (a + 1) * cols;

        for (int b = 0; b < cols - 1; ++b) {
            int sum1 =
                matrix[a0 + b] +
                matrix[a0 + (b + 1)] +
                matrix[a1 + b] +
                matrix[a1 + (b + 1)];

            for (int c = a; c < rows - 1; ++c) {
                const int32_t *row0 = (const int32_t *)(matrix + c * cols);
                const int32_t *row1 = (const int32_t *)(matrix + (c + 1) * cols);
                int d = (c == a) ? b : 0;

                int rem = (cols - 1) - d;
                if (rem <= 0) {
                    continue;
                }

                size_t vlmax = __riscv_vsetvl_e32m1((size_t)rem);
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
                vint32m1_t vacc = vzero;

                while (d < cols - 1) {
                    size_t avl = (size_t)((cols - 1) - d);
                    size_t vl = __riscv_vsetvl_e32m1(avl);

                    vint32m1_t v0 = __riscv_vle32_v_i32m1(row0 + d, vl);
                    vint32m1_t v1 = __riscv_vle32_v_i32m1(row0 + d + 1, vl);
                    vint32m1_t v2 = __riscv_vle32_v_i32m1(row1 + d, vl);
                    vint32m1_t v3 = __riscv_vle32_v_i32m1(row1 + d + 1, vl);

                    vint32m1_t s01 = __riscv_vadd_vv_i32m1(v0, v1, vl);
                    vint32m1_t s23 = __riscv_vadd_vv_i32m1(v2, v3, vl);
                    vint32m1_t sum2 = __riscv_vadd_vv_i32m1(s01, s23, vl);
                    vint32m1_t total = __riscv_vadd_vx_i32m1(sum2, sum1, vl);

                    vbool32_t meq = __riscv_vmseq(total, (int32_t)target, vl);
                    vint32m1_t vhit = __riscv_vmerge_vxm_i32m1(vzero, 1, meq, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, vhit, vl);

                    d += (int)vl;
                }

                vint32m1_t sumv = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
                int32_t tmp = 0;
                __riscv_vse32_v_i32m1(&tmp, sumv, 1);
                hits += (int)tmp;
            }
        }
    }

    return hits;
}
