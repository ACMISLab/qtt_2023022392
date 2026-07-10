/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4124
 * Dataset record id: teacher::codenet_9e551649446eb8d6_variant_b::grounded_direct_v1
 * sample_id: codenet_9e551649446eb8d6_variant_b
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
void accumulate_and_partition_rows(const int *input, int *output, int rows, int cols, int radius) {
    int r;
    if (!input || !output || rows <= 0 || cols <= 0) {
        return;
    }
    if (radius < 0) {
        radius = 0;
    }

    r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int r0 = r - radius;
            int r1 = r + radius;
            int sum = 0;

            if (r0 < 0) {
                r0 = 0;
            }
            if (r1 >= rows) {
                r1 = rows - 1;
            }

            int rr = r0;
            while (rr <= r1) {
                int c0 = c - radius;
                int c1 = c + radius;
                int base = rr * cols;

                if (c0 < 0) {
                    c0 = 0;
                }
                if (c1 >= cols) {
                    c1 = cols - 1;
                }

                int cc = c0;
                while (cc <= c1) {
                    sum += input[base + cc];
                    cc++;
                }
                rr++;
            }

            output[r * cols + c] = sum;
            c++;
        }
        r++;
    }

    r = 0;
    while (r < rows) {
        int left = 0;
        int right = cols - 1;

        if (right > left) {
            int base = r * cols;
            int pivot_col = left + (right - left) / 2;
            int pivot_value = output[base + pivot_col];
            int tmp = output[base + left];
            int i = left + 1;
            int j = right;

            output[base + pivot_col] = tmp;
            output[base + left] = pivot_value;

            while (1) {
                while (i <= right && output[base + i] <= pivot_value) {
                    i++;
                }
                while (j > left && output[base + j] > pivot_value) {
                    j--;
                }
                if (i >= j) {
                    break;
                }

                tmp = output[base + i];
                output[base + i] = output[base + j];
                output[base + j] = tmp;
                i++;
                j--;
            }

            output[base + left] = output[base + j];
            output[base + j] = pivot_value;
        }

        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void accumulate_and_partition_rows(const int *input, int *output, int rows, int cols, int radius)
{
    int r;
    if (!input || !output || rows <= 0 || cols <= 0) {
        return;
    }
    if (radius < 0) {
        radius = 0;
    }

    r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int r0 = r - radius;
            int r1 = r + radius;

            if (r0 < 0) {
                r0 = 0;
            }
            if (r1 >= rows) {
                r1 = rows - 1;
            }

            int c0 = c - radius;
            int c1 = c + radius;

            if (c0 < 0) {
                c0 = 0;
            }
            if (c1 >= cols) {
                c1 = cols - 1;
            }

            int rem_cols = c1 - c0 + 1;
            size_t vlmax = __riscv_vsetvl_e32m1((size_t)rem_cols);
            size_t full = ((size_t)rem_cols / vlmax) * vlmax;
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
            int tail_sum = 0;

            int rr = r0;
            while (rr <= r1) {
                const int *row_ptr = input + (size_t)rr * (size_t)cols + (size_t)c0;

                size_t off = 0;
                while (off < full) {
                    vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + off), vlmax);
                    vacc = __riscv_vadd_vv_i32m1(vacc, v, vlmax);
                    off += vlmax;
                }
                for (int cc = (int)full; cc < rem_cols; ++cc) {
                    tail_sum += row_ptr[cc];
                }
                rr++;
            }

            vint32m1_t zero = __riscv_vmv_v_x_i32m1(0, vlmax);
            vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, zero, vlmax);
            int sum = (int)__riscv_vmv_x_s_i32m1_i32(red) + tail_sum;
            output[r * cols + c] = sum;
            c++;
        }
        r++;
    }

    r = 0;
    while (r < rows) {
        int left = 0;
        int right = cols - 1;

        if (right > left) {
            int base = r * cols;
            int pivot_col = left + (right - left) / 2;
            int pivot_value = output[base + pivot_col];
            int tmp = output[base + left];
            int i = left + 1;
            int j = right;

            output[base + pivot_col] = tmp;
            output[base + left] = pivot_value;

            while (1) {
                while (i <= right && output[base + i] <= pivot_value) {
                    i++;
                }
                while (j > left && output[base + j] > pivot_value) {
                    j--;
                }
                if (i >= j) {
                    break;
                }

                tmp = output[base + i];
                output[base + i] = output[base + j];
                output[base + j] = tmp;
                i++;
                j--;
            }

            output[base + left] = output[base + j];
            output[base + j] = pivot_value;
        }

        r++;
    }
}
