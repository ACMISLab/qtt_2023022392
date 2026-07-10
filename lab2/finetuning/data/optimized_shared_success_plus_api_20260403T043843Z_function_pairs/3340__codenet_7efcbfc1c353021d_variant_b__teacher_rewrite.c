/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3340
 * Dataset record id: teacher::codenet_7efcbfc1c353021d_variant_b::grounded_direct_v1
 * sample_id: codenet_7efcbfc1c353021d_variant_b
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
void accumulate_periodic_neighborhood(const int *src, int rows, int cols, int stride, int *dst) {
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols) {
        return;
    }

    for (int i = 0; i < rows; ++i) {
        int base = i * stride;
        for (int j = 0; j < cols; ++j) {
            dst[base + j] = 0;
        }
    }

    for (int i = 1; i < rows - 1; ++i) {
        for (int j = 1; j < cols - 1; ++j) {
            int idx = i * stride + j;
            if (src[idx] <= 0 || dst[idx] != 0) {
                continue;
            }

            int local_sum =
                src[(i - 1) * stride + (j - 1)] + src[(i - 1) * stride + j] + src[(i - 1) * stride + (j + 1)] +
                src[i * stride + (j - 1)]       + src[i * stride + j]       + src[i * stride + (j + 1)] +
                src[(i + 1) * stride + (j - 1)] + src[(i + 1) * stride + j] + src[(i + 1) * stride + (j + 1)];

            dst[idx] = local_sum;

            if (i > 1 && j > 1) {
                for (int r = i + i; r < rows - 1; r += i) {
                    int row_base = r * stride;
                    for (int c = j + j; c < cols - 1; c += j) {
                        dst[row_base + c] += local_sum;
                    }
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void accumulate_periodic_neighborhood(const int *src, int rows, int cols, int stride, int *dst)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols) {
        return;
    }

    for (int i = 0; i < rows; ++i) {
        int base = i * stride;
        int j = 0;
        while (j < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - j));
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(dst + base + j, vzero, vl);
            j += (int)vl;
        }
    }

    if (rows < 3 || cols < 3) {
        return;
    }

    for (int i = 1; i < rows - 1; ++i) {
        const int *row_prev = src + (i - 1) * stride;
        const int *row_curr = src + i * stride;
        const int *row_next = src + (i + 1) * stride;
        int *dst_row = dst + i * stride;

        for (int j = 1; j < cols - 1; ++j) {
            if (row_curr[j] <= 0 || dst_row[j] != 0) {
                continue;
            }

            int local_sum =
                row_prev[j - 1] + row_prev[j] + row_prev[j + 1] +
                row_curr[j - 1] + row_curr[j] + row_curr[j + 1] +
                row_next[j - 1] + row_next[j] + row_next[j + 1];

            dst_row[j] = local_sum;

            if (i > 1 && j > 1) {
                ptrdiff_t c_stride_bytes = (ptrdiff_t)j * (ptrdiff_t)sizeof(int32_t);
                for (int r = i + i; r < rows - 1; r += i) {
                    int *dst_r = dst + r * stride;
                    int c = j + j;
                    while (c < cols - 1) {
                        int count = (cols - 1 - c + j - 1) / j;
                        size_t vl = __riscv_vsetvl_e32m1((size_t)count);

                        int32_t *base = (int32_t *)(dst_r + c);
                        vint32m1_t v = __riscv_vlse32_v_i32m1(base, c_stride_bytes, vl);
                        v = __riscv_vadd_vx_i32m1(v, local_sum, vl);
                        __riscv_vsse32_v_i32m1(base, c_stride_bytes, v, vl);

                        c += (int)vl * j;
                    }
                }
            }
        }
    }
}
