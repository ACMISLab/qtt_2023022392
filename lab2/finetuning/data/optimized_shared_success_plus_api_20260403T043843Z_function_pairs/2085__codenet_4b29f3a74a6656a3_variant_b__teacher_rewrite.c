/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2085
 * Dataset record id: teacher::codenet_4b29f3a74a6656a3_variant_b::grounded_direct_v1
 * sample_id: codenet_4b29f3a74a6656a3_variant_b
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
void prime_stride_stencil(int rows, int cols, const int matrix[rows][cols], int score[rows][cols]) {
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            score[r][c] = 0;
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int v = matrix[r][c];
            if (v < 2) {
                continue;
            }

            int is_prime = 1;
            for (int d = 2; d <= v / d; ++d) {
                if (v % d == 0) {
                    is_prime = 0;
                    break;
                }
            }
            if (!is_prime) {
                continue;
            }

            for (int step = 0; step < cols; step += v) {
                int cc = c + step;
                if (cc >= cols) {
                    break;
                }

                score[r][cc] += v;
                if (r > 0) {
                    score[r - 1][cc] += 1;
                }
                if (r + 1 < rows) {
                    score[r + 1][cc] += 1;
                }
                if (cc > 0) {
                    score[r][cc - 1] += 1;
                }
                if (cc + 1 < cols) {
                    score[r][cc + 1] += 1;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void prime_stride_stencil(int rows, int cols, const int matrix[rows][cols], int score[rows][cols])
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)&score[r][c], vz, vl);
            c += (int)vl;
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int v = matrix[r][c];
            if (v < 2) {
                continue;
            }

            int is_prime = 1;
            for (int d = 2; d <= v / d; ++d) {
                if (v % d == 0) {
                    is_prime = 0;
                    break;
                }
            }
            if (!is_prime) {
                continue;
            }

            int max_step = cols - c;
            for (int step = 0; step < max_step; step += v) {
                int cc = c + step;

                score[r][cc] += v;
                if (r > 0) {
                    score[r - 1][cc] += 1;
                }
                if (r + 1 < rows) {
                    score[r + 1][cc] += 1;
                }
                if (cc > 0) {
                    score[r][cc - 1] += 1;
                }
                if (cc + 1 < cols) {
                    score[r][cc + 1] += 1;
                }
            }
        }
    }
}
