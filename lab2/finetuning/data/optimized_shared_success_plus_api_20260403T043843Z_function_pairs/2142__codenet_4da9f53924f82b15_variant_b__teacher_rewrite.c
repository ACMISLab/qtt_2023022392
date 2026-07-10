/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2142
 * Dataset record id: teacher::codenet_4da9f53924f82b15_variant_b::grounded_direct_v1
 * sample_id: codenet_4da9f53924f82b15_variant_b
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
void accumulate_multiples_neighborhood(int rows, int cols, const int matrix[rows][cols], int score[rows][cols]) {
    if (rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            score[r][c] = 0;
        }
    }

    int total = rows * cols;
    for (int base = 2; base < total; ++base) {
        for (int idx = base + base; idx < total; idx += base) {
            int r = idx / cols;
            int c = idx - r * cols;
            int local_sum = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    local_sum += matrix[rr][cc];
                }
            }

            score[r][c] += local_sum;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void accumulate_multiples_neighborhood(int rows, int cols, const int matrix[rows][cols], int score[rows][cols])
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(&score[r][c], vzero, vl);
            c += (int)vl;
        }
    }

    int total = rows * cols;
    for (int base = 2; base < total; ++base) {
        for (int idx = base + base; idx < total; idx += base) {
            int r = idx / cols;
            int c = idx - r * cols;
            int cc0 = c - 1;
            if (cc0 < 0) {
                cc0 = 0;
            }
            int cc1 = c + 1;
            if (cc1 >= cols) {
                cc1 = cols - 1;
            }

            size_t vl = __riscv_vsetvl_e32m1((size_t)(cc1 - cc0 + 1));
            vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);

            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if ((unsigned)rr >= (unsigned)rows) {
                    continue;
                }
                vint32m1_t v = __riscv_vle32_v_i32m1(&matrix[rr][cc0], vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, v, vl);
            }

            vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vsum, __riscv_vmv_v_x_i32m1(0, 1), vl);
            score[r][c] += __riscv_vmv_x_s_i32m1_i32(red);
        }
    }
}
