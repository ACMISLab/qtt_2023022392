/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3378
 * Dataset record id: teacher::codenet_80a92c10cfa1c00b_variant_b::grounded_direct_v1
 * sample_id: codenet_80a92c10cfa1c00b_variant_b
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
int count_block_2x2_sum_matches(const int *matrix, int rows, int cols, int target)
{
    int matches = 0;
    if (rows < 2 || cols < 2) {
        return 0;
    }

    for (int block_r = 0; block_r < rows - 1; block_r += 4) {
        int r_stop = block_r + 4;
        if (r_stop > rows - 1) {
            r_stop = rows - 1;
        }

        for (int block_c = 0; block_c < cols - 1; block_c += 4) {
            int c_stop = block_c + 4;
            if (c_stop > cols - 1) {
                c_stop = cols - 1;
            }

            for (int i = block_r; i < r_stop; ++i) {
                for (int j = block_c; j < c_stop; ++j) {
                    const int *p = matrix + i * cols + j;
                    int local_sum = p[0] + p[1] + p[cols] + p[cols + 1];
                    if (local_sum == target) {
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
int count_block_2x2_sum_matches(const int *matrix, int rows, int cols, int target)
{
    int matches = 0;
    if (rows < 2 || cols < 2) {
        return 0;
    }

    for (int block_r = 0; block_r < rows - 1; block_r += 4) {
        int r_stop = block_r + 4;
        if (r_stop > rows - 1) {
            r_stop = rows - 1;
        }

        for (int block_c = 0; block_c < cols - 1; block_c += 4) {
            int c_stop = block_c + 4;
            if (c_stop > cols - 1) {
                c_stop = cols - 1;
            }

            for (int i = block_r; i < r_stop; ++i) {
                const int32_t *row0 = (const int32_t *)matrix + i * cols;
                const int32_t *row1 = row0 + cols;

                const int span = c_stop - block_c;
                size_t vlmax = __riscv_vsetvl_e32m1((size_t)span);
                vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

                int j = block_c;
                while (j < c_stop) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(c_stop - j));
                    vint32m1_t v0 = __riscv_vle32_v_i32m1(row0 + j, vl);
                    vint32m1_t v1 = __riscv_vle32_v_i32m1(row0 + j + 1, vl);
                    vint32m1_t v2 = __riscv_vle32_v_i32m1(row1 + j, vl);
                    vint32m1_t v3 = __riscv_vle32_v_i32m1(row1 + j + 1, vl);

                    vint32m1_t vs = __riscv_vadd_vv_i32m1(v0, v1, vl);
                    vs = __riscv_vadd_vv_i32m1(vs, v2, vl);
                    vs = __riscv_vadd_vv_i32m1(vs, v3, vl);

                    vbool32_t m = __riscv_vmseq_vx_i32m1_b32(vs, target, vl);
                    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                    vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
                    vint32m1_t vmatch = __riscv_vmerge_vvm_i32m1(vzero, vone, m, vl);

                    vacc = __riscv_vadd_vv_i32m1(vacc, vmatch, vl);
                    j += (int)vl;
                }

                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
                vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
                matches += __riscv_vmv_x_s_i32m1_i32(vred);
            }
        }
    }

    return matches;
}
