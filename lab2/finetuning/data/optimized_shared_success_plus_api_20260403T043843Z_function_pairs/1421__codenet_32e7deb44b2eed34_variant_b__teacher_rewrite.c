/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1421
 * Dataset record id: teacher::codenet_32e7deb44b2eed34_variant_b::grounded_direct_v1
 * sample_id: codenet_32e7deb44b2eed34_variant_b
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
int sieve_like_matrix_filter(const int *src, int rows, int cols, int radius, int threshold, unsigned char *keep) {
    if (src == 0 || keep == 0 || rows <= 0 || cols <= 0 || radius < 0) {
        return 0;
    }

    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            int r0 = i - radius;
            int r1 = i + radius;
            int c0 = j - radius;
            int c1 = j + radius;
            int sum = 0;

            if (r0 < 0) r0 = 0;
            if (c0 < 0) c0 = 0;
            if (r1 >= rows) r1 = rows - 1;
            if (c1 >= cols) c1 = cols - 1;

            for (int r = r0; r <= r1; ++r) {
                const int *row_ptr = src + r * cols;
                for (int c = c0; c <= c1; ++c) {
                    sum += row_ptr[c];
                }
            }

            keep[i * cols + j] = (sum >= threshold) ? 1u : 0u;
        }
    }

    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            int idx = i * cols + j;
            if (keep[idx] == 0) {
                continue;
            }

            int pivot = src[idx];
            int row_step = i + 1;
            int col_step = j + 1;

            for (int r = i + row_step; r < rows; r += row_step) {
                int ridx = r * cols + j;
                if (keep[ridx] && src[ridx] <= pivot) {
                    keep[ridx] = 0;
                }
            }

            for (int c = j + col_step; c < cols; c += col_step) {
                int cidx = i * cols + c;
                if (keep[cidx] && src[cidx] < pivot) {
                    keep[cidx] = 0;
                }
            }
        }
    }

    int count = 0;
    for (int k = 0; k < rows * cols; ++k) {
        if (keep[k]) {
            ++count;
        }
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sieve_like_matrix_filter(const int *src, int rows, int cols, int radius, int threshold, unsigned char *keep)
{
    if (src == 0 || keep == 0 || rows <= 0 || cols <= 0 || radius < 0) {
        return 0;
    }

    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            int r0 = i - radius;
            int r1 = i + radius;
            int c0 = j - radius;
            int c1 = j + radius;
            int sum = 0;

            if (r0 < 0) r0 = 0;
            if (c0 < 0) c0 = 0;
            if (r1 >= rows) r1 = rows - 1;
            if (c1 >= cols) c1 = cols - 1;

            int width = c1 - c0 + 1;
            size_t vlmax = __riscv_vsetvl_e32m1((size_t)width);
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

            for (int r = r0; r <= r1; ++r) {
                const int *row_ptr = src + (r * cols) + c0;
                int c = 0;
                while (c < width) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(width - c));
                    vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + c), vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
                    c += (int)vl;
                }
            }

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
            vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
            int32_t sum32 = 0;
            __riscv_vse32_v_i32m1(&sum32, red, (size_t)1);
            sum = (int)sum32;

            keep[i * cols + j] = (sum >= threshold) ? 1u : 0u;
        }
    }

    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            int idx = i * cols + j;
            if (keep[idx] == 0) {
                continue;
            }

            int pivot = src[idx];
            int row_step = i + 1;
            int col_step = j + 1;

            for (int r = i + row_step; r < rows; r += row_step) {
                int ridx = r * cols + j;
                if (keep[ridx] && src[ridx] <= pivot) {
                    keep[ridx] = 0;
                }
            }

            for (int c = j + col_step; c < cols; c += col_step) {
                int cidx = i * cols + c;
                if (keep[cidx] && src[cidx] < pivot) {
                    keep[cidx] = 0;
                }
            }
        }
    }

    int count = 0;
    int total = rows * cols;
    for (int k = 0; k < total; ++k) {
        if (keep[k]) {
            ++count;
        }
    }

    return count;
}
