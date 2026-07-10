/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2579
 * Dataset record id: teacher::codenet_5d4bd6960bd88c5f_variant_b::grounded_direct_v1
 * sample_id: codenet_5d4bd6960bd88c5f_variant_b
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
void diagonal_multiple_neighborhood_accumulate(const int *src, int rows, int cols, int *dst) {
    if (rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int base = r * cols;
        for (int c = 0; c < cols; ++c) {
            dst[base + c] = src[base + c];
        }
    }

    int limit = rows < cols ? rows : cols;
    for (int i = 2; i < limit; ++i) {
        int diag_idx = i * cols + i;
        if (dst[diag_idx] != 0) {
            for (int j = 2; i * j < limit; ++j) {
                int t = i * j;
                int r0 = t > 0 ? t - 1 : 0;
                int r1 = (t + 1 < rows) ? (t + 1) : (rows - 1);
                int c0 = t > 0 ? t - 1 : 0;
                int c1 = (t + 1 < cols) ? (t + 1) : (cols - 1);

                int sum = 0;
                for (int r = r0; r <= r1; ++r) {
                    int base = r * cols;
                    for (int c = c0; c <= c1; ++c) {
                        sum += src[base + c];
                    }
                }

                dst[t * cols + t] = sum;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void diagonal_multiple_neighborhood_accumulate(const int *src, int rows, int cols, int *dst)
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        size_t base = (size_t)r * (size_t)cols;
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)(cols - c));
            vint32m8_t v = __riscv_vle32_v_i32m8(src + base + (size_t)c, vl);
            __riscv_vse32_v_i32m8(dst + base + (size_t)c, v, vl);
            c += (int)vl;
        }
    }

    int limit = rows < cols ? rows : cols;
    for (int i = 2; i < limit; ++i) {
        int diag_idx = i * cols + i;
        if (dst[diag_idx] != 0) {
            for (int j = 2; i * j < limit; ++j) {
                int t = i * j;
                int r0 = t > 0 ? t - 1 : 0;
                int r1 = (t + 1 < rows) ? (t + 1) : (rows - 1);
                int c0 = t > 0 ? t - 1 : 0;
                int c1 = (t + 1 < cols) ? (t + 1) : (cols - 1);

                int sum = 0;
                for (int rr = r0; rr <= r1; ++rr) {
                    int row_base = rr * cols;
                    for (int cc = c0; cc <= c1; ++cc) {
                        sum += src[row_base + cc];
                    }
                }

                dst[t * cols + t] = sum;
            }
        }
    }
}
