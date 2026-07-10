/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4279
 * Dataset record id: teacher::codenet_a456546179b9f1a4_variant_b::grounded_direct_v1
 * sample_id: codenet_a456546179b9f1a4_variant_b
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
int update_matrix_with_strided_mask(int rows, int cols,
                                    const int active[rows],
                                    const int input[rows][cols],
                                    int output[rows][cols]) {
    int checksum = 0;

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            output[r][c] = input[r][c];
        }
    }

    for (int i = 1; i < rows; ++i) {
        if (active[i]) {
            int start = i * i;
            if (start >= cols) {
                start = i;
            }
            for (int j = start; j < cols; j += i) {
                output[i][j] = 0;
                if (i > 0) {
                    output[i - 1][j] += 1;
                }
                if (i + 1 < rows) {
                    output[i + 1][j] += 1;
                }
            }
        }
    }

    for (int r = 0; r + 1 < rows; ++r) {
        for (int c = 0; c + 1 < cols; ++c) {
            checksum += output[r][c] + output[r][c + 1]
                      + output[r + 1][c] + output[r + 1][c + 1];
        }
    }

    return checksum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int update_matrix_with_strided_mask(int rows, int cols, const int active[rows], const int input[rows][cols], int output[rows][cols])
{
    int checksum = 0;

    for (int r = 0; r < rows; ++r) {
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)&input[r][c], vl);
            __riscv_vse32_v_i32m1((int32_t *)&output[r][c], v, vl);
            c += (int)vl;
        }
    }

    for (int i = 1; i < rows; ++i) {
        if (active[i]) {
            int start = i * i;
            if (start >= cols) {
                start = i;
            }
            for (int j = start; j < cols; j += i) {
                output[i][j] = 0;
                output[i - 1][j] += 1;
                if (i + 1 < rows) {
                    output[i + 1][j] += 1;
                }
            }
        }
    }

    if (rows > 1 && cols > 1) {
        int limit = cols - 1;
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)limit);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        for (int r = 0; r + 1 < rows; ++r) {
            int c = 0;
            while (c < limit) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(limit - c));
                const int32_t *row0 = (const int32_t *)&output[r][c];
                const int32_t *row1 = (const int32_t *)&output[r + 1][c];

                vint32m1_t v00 = __riscv_vle32_v_i32m1(row0, vl);
                vint32m1_t v01 = __riscv_vle32_v_i32m1(row0 + 1, vl);
                vint32m1_t v10 = __riscv_vle32_v_i32m1(row1, vl);
                vint32m1_t v11 = __riscv_vle32_v_i32m1(row1 + 1, vl);

                vint32m1_t vs = __riscv_vadd_vv_i32m1(v00, v01, vl);
                vs = __riscv_vadd_vv_i32m1(vs, v10, vl);
                vs = __riscv_vadd_vv_i32m1(vs, v11, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, vs, vl);

                c += (int)vl;
            }
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        checksum = __riscv_vmv_x_s_i32m1_i32(vred);
    }

    return checksum;
}
