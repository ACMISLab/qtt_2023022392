/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2584
 * Dataset record id: teacher::codenet_5d7121e8e7335a05_variant_b::grounded_direct_v1
 * sample_id: codenet_5d7121e8e7335a05_variant_b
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
void refine_matrix_with_bisweep(int rows, int cols, int *matrix, int passes)
{
    int p, r, c;

    if (rows <= 0 || cols <= 0 || passes <= 0 || matrix == 0) {
        return;
    }

    for (p = 0; p < passes; ++p) {
        for (r = 1; r < rows - 1; ++r) {
            for (c = 1; c < cols - 1; ++c) {
                int idx = r * cols + c;
                int sum = matrix[idx - cols - 1] + matrix[idx - cols] + matrix[idx - cols + 1]
                        + matrix[idx - 1] + matrix[idx] + matrix[idx + 1]
                        + matrix[idx + cols - 1] + matrix[idx + cols] + matrix[idx + cols + 1];
                int avg = sum / 9;

                if (matrix[idx] > avg) {
                    matrix[idx] = (matrix[idx] + avg) / 2;
                }
            }
        }

        for (r = 0; r < rows; ++r) {
            int base = r * cols;

            for (c = 1; c < cols; ++c) {
                if (matrix[base + c] < matrix[base + c - 1]) {
                    int t = matrix[base + c];
                    matrix[base + c] = matrix[base + c - 1];
                    matrix[base + c - 1] = t;
                }
            }

            for (c = cols - 1; c >= 1; --c) {
                if (matrix[base + c] < matrix[base + c - 1]) {
                    int t = matrix[base + c];
                    matrix[base + c] = matrix[base + c - 1];
                    matrix[base + c - 1] = t;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void refine_matrix_with_bisweep(int rows, int cols, int *matrix, int passes)
{
    int p, r, c;

    if (rows <= 0 || cols <= 0 || passes <= 0 || matrix == 0) {
        return;
    }

    for (p = 0; p < passes; ++p) {
        for (r = 1; r < rows - 1; ++r) {
            int row_prev_base = (r - 1) * cols;
            int row_base = r * cols;
            int row_next_base = (r + 1) * cols;

            int cmax = cols - 1;
            for (c = 1; c < cmax; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cmax - c));

                const int32_t *prev = (const int32_t *)(matrix + row_prev_base + c - 1);
                const int32_t *cur = (const int32_t *)(matrix + row_base + c - 1);
                const int32_t *next = (const int32_t *)(matrix + row_next_base + c - 1);

                vint32m1_t p0 = __riscv_vle32_v_i32m1(prev + 0, vl);
                vint32m1_t p1 = __riscv_vle32_v_i32m1(prev + 1, vl);
                vint32m1_t p2 = __riscv_vle32_v_i32m1(prev + 2, vl);

                vint32m1_t c0 = __riscv_vle32_v_i32m1(cur + 0, vl);
                vint32m1_t c1 = __riscv_vle32_v_i32m1(cur + 1, vl);
                vint32m1_t c2 = __riscv_vle32_v_i32m1(cur + 2, vl);

                vint32m1_t n0 = __riscv_vle32_v_i32m1(next + 0, vl);
                vint32m1_t n1 = __riscv_vle32_v_i32m1(next + 1, vl);
                vint32m1_t n2 = __riscv_vle32_v_i32m1(next + 2, vl);

                vint32m1_t sum = __riscv_vadd_vv_i32m1(p0, p1, vl);
                sum = __riscv_vadd_vv_i32m1(sum, p2, vl);
                sum = __riscv_vadd_vv_i32m1(sum, c0, vl);
                sum = __riscv_vadd_vv_i32m1(sum, c1, vl);
                sum = __riscv_vadd_vv_i32m1(sum, c2, vl);
                sum = __riscv_vadd_vv_i32m1(sum, n0, vl);
                sum = __riscv_vadd_vv_i32m1(sum, n1, vl);
                sum = __riscv_vadd_vv_i32m1(sum, n2, vl);

                vint32m1_t avg = __riscv_vdiv_vx_i32m1(sum, 9, vl);
                vbool32_t gt = __riscv_vmsgt_vv_i32m1_b32(c1, avg, vl);

                vint32m1_t newv = __riscv_vadd_vv_i32m1(c1, avg, vl);
                newv = __riscv_vdiv_vx_i32m1(newv, 2, vl);
                __riscv_vse32_v_i32m1_m(gt, (int32_t *)(matrix + row_base + c), newv, vl);

                c += (int)vl;
            }
        }

        for (r = 0; r < rows; ++r) {
            int base = r * cols;

            for (c = 1; c < cols; ++c) {
                if (matrix[base + c] < matrix[base + c - 1]) {
                    int t = matrix[base + c];
                    matrix[base + c] = matrix[base + c - 1];
                    matrix[base + c - 1] = t;
                }
            }

            for (c = cols - 1; c >= 1; --c) {
                if (matrix[base + c] < matrix[base + c - 1]) {
                    int t = matrix[base + c];
                    matrix[base + c] = matrix[base + c - 1];
                    matrix[base + c - 1] = t;
                }
            }
        }
    }
}
