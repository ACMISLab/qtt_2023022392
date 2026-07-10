/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3687
 * Dataset record id: teacher::codenet_8d225ae426b80961_variant_b::grounded_direct_v1
 * sample_id: codenet_8d225ae426b80961_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int max_3x3_patch_sum(const int *matrix, int rows, int cols, int stride)
{
    int r, c, dr, dc;
    int best;

    if (matrix == 0 || rows <= 0 || cols <= 0 || stride < cols) {
        return 0;
    }

    if (rows < 3 || cols < 3) {
        best = matrix[0];
        for (r = 0; r < rows; ++r) {
            const int *row_ptr = matrix + r * stride;
            for (c = 0; c < cols; ++c) {
                if (row_ptr[c] > best) {
                    best = row_ptr[c];
                }
            }
        }
        return best;
    }

    best = matrix[0] + matrix[1] + matrix[2]
         + matrix[stride] + matrix[stride + 1] + matrix[stride + 2]
         + matrix[2 * stride] + matrix[2 * stride + 1] + matrix[2 * stride + 2];

    for (r = 0; r <= rows - 3; ++r) {
        for (c = 0; c <= cols - 3; ++c) {
            int sum = 0;
            for (dr = 0; dr < 3; ++dr) {
                const int *row_ptr = matrix + (r + dr) * stride + c;
                for (dc = 0; dc < 3; ++dc) {
                    sum += row_ptr[dc];
                }
            }
            if (sum > best) {
                best = sum;
            }
        }
    }

    return best;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int max_3x3_patch_sum(const int *matrix, int rows, int cols, int stride)
{
    int best;

    if (matrix == 0 || rows <= 0 || cols <= 0 || stride < cols) {
        return 0;
    }

    if (rows < 3 || cols < 3) {
        best = matrix[0];

        const size_t vlmax = __riscv_vsetvl_e32m1((size_t)cols);
        vint32m1_t vbest = __riscv_vmv_v_x_i32m1(best, vlmax);

        for (int r = 0; r < rows; ++r) {
            const int *row_ptr = matrix + r * stride;

            int c = 0;
            for (; c + (int)vlmax <= cols; c += (int)vlmax) {
                const size_t vl = vlmax;
                vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + c), vl);
                vbest = __riscv_vmax_vv_i32m1(vbest, v, vl);
            }
            for (; c < cols; ++c) {
                const int v = row_ptr[c];
                if (v > best) {
                    best = v;
                }
            }
        }

        {
            vint32m1_t v_red = __riscv_vredmax_vs_i32m1_i32m1(vbest, vbest, vlmax);
            int32_t best_vec = (int32_t)best;
            __riscv_vse32_v_i32m1(&best_vec, v_red, 1);
            if ((int)best_vec > best) {
                best = (int)best_vec;
            }
        }

        return best;
    }

    best = matrix[0] + matrix[1] + matrix[2] + matrix[stride] + matrix[stride + 1] +
           matrix[stride + 2] + matrix[2 * stride] + matrix[2 * stride + 1] +
           matrix[2 * stride + 2];

    const int count = cols - 2;
    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint32m1_t vbest = __riscv_vmv_v_x_i32m1(best, vlmax);

    for (int r = 0; r <= rows - 3; ++r) {
        const int *row0 = matrix + r * stride;
        const int *row1 = row0 + stride;
        const int *row2 = row1 + stride;

        int c = 0;
        for (; c + (int)vlmax <= count; c += (int)vlmax) {
            const size_t vl = vlmax;

            vint32m1_t a0 = __riscv_vle32_v_i32m1((const int32_t *)(row0 + c), vl);
            vint32m1_t a1 = __riscv_vle32_v_i32m1((const int32_t *)(row0 + c + 1), vl);
            vint32m1_t a2 = __riscv_vle32_v_i32m1((const int32_t *)(row0 + c + 2), vl);

            vint32m1_t b0 = __riscv_vle32_v_i32m1((const int32_t *)(row1 + c), vl);
            vint32m1_t b1 = __riscv_vle32_v_i32m1((const int32_t *)(row1 + c + 1), vl);
            vint32m1_t b2 = __riscv_vle32_v_i32m1((const int32_t *)(row1 + c + 2), vl);

            vint32m1_t d0 = __riscv_vle32_v_i32m1((const int32_t *)(row2 + c), vl);
            vint32m1_t d1 = __riscv_vle32_v_i32m1((const int32_t *)(row2 + c + 1), vl);
            vint32m1_t d2 = __riscv_vle32_v_i32m1((const int32_t *)(row2 + c + 2), vl);

            vint32m1_t sum = __riscv_vadd_vv_i32m1(a0, a1, vl);
            sum = __riscv_vadd_vv_i32m1(sum, a2, vl);
            sum = __riscv_vadd_vv_i32m1(sum, b0, vl);
            sum = __riscv_vadd_vv_i32m1(sum, b1, vl);
            sum = __riscv_vadd_vv_i32m1(sum, b2, vl);
            sum = __riscv_vadd_vv_i32m1(sum, d0, vl);
            sum = __riscv_vadd_vv_i32m1(sum, d1, vl);
            sum = __riscv_vadd_vv_i32m1(sum, d2, vl);

            vbest = __riscv_vmax_vv_i32m1(vbest, sum, vl);
        }

        for (; c < count; ++c) {
            int sum = row0[c] + row0[c + 1] + row0[c + 2] + row1[c] + row1[c + 1] +
                      row1[c + 2] + row2[c] + row2[c + 1] + row2[c + 2];
            if (sum > best) {
                best = sum;
            }
        }
    }

    {
        vint32m1_t v_red = __riscv_vredmax_vs_i32m1_i32m1(vbest, vbest, vlmax);
        int32_t best_vec = (int32_t)best;
        __riscv_vse32_v_i32m1(&best_vec, v_red, 1);
        if ((int)best_vec > best) {
            best = (int)best_vec;
        }
    }

    return best;
}
