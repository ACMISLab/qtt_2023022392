/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0429
 * Dataset record id: teacher::codenet_09df61bc2edd7f8f_variant_b::grounded_direct_v1
 * sample_id: codenet_09df61bc2edd7f8f_variant_b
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
int refine_matrix_patch(const int *matrix, int rows, int cols, int *out) {
    if (matrix == 0 || out == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    int all_minus_rows = 0;

    for (int r = 0; r < rows; ++r) {
        int base = r * cols;
        int all_minus = 1;
        int row_min = matrix[base];

        for (int c = 0; c < cols; ++c) {
            int v = matrix[base + c];
            if (v >= 0) {
                all_minus = 0;
            }
            if (v < row_min) {
                row_min = v;
            }
        }

        if (all_minus) {
            ++all_minus_rows;
        }

        for (int c = 0; c < cols; ++c) {
            int acc = matrix[base + c];
            int count = 1;

            if (c > 0) {
                acc += matrix[base + c - 1];
                ++count;
            }
            if (c + 1 < cols) {
                acc += matrix[base + c + 1];
                ++count;
            }
            if (r > 0) {
                acc += matrix[base - cols + c];
                ++count;
            }
            if (r + 1 < rows) {
                acc += matrix[base + cols + c];
                ++count;
            }

            int smoothed = acc / count;
            out[base + c] = all_minus ? (smoothed - row_min) : smoothed;
        }
    }

    return all_minus_rows;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int refine_matrix_patch(const int *matrix, int rows, int cols, int *out)
{
    if (matrix == 0 || out == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    uintptr_t matrix_begin = (uintptr_t)(const void *)matrix;
    uintptr_t matrix_end =
        matrix_begin + (uintptr_t)((size_t)rows * (size_t)cols * sizeof(int));
    uintptr_t out_begin = (uintptr_t)(void *)out;
    uintptr_t out_end =
        out_begin + (uintptr_t)((size_t)rows * (size_t)cols * sizeof(int));

    if (!(out_end <= matrix_begin || matrix_end <= out_begin)) {
        int all_minus_rows = 0;

        for (int r = 0; r < rows; ++r) {
            int base = r * cols;
            int all_minus = 1;
            int row_min = matrix[base];

            for (int c = 0; c < cols; ++c) {
                int v = matrix[base + c];
                if (v >= 0) {
                    all_minus = 0;
                }
                if (v < row_min) {
                    row_min = v;
                }
            }

            if (all_minus) {
                ++all_minus_rows;
            }

            for (int c = 0; c < cols; ++c) {
                int acc = matrix[base + c];
                int count = 1;

                if (c > 0) {
                    acc += matrix[base + c - 1];
                    ++count;
                }
                if (c + 1 < cols) {
                    acc += matrix[base + c + 1];
                    ++count;
                }
                if (r > 0) {
                    acc += matrix[base - cols + c];
                    ++count;
                }
                if (r + 1 < rows) {
                    acc += matrix[base + cols + c];
                    ++count;
                }

                int smoothed = acc / count;
                out[base + c] = all_minus ? (smoothed - row_min) : smoothed;
            }
        }

        return all_minus_rows;
    }

    int all_minus_rows = 0;

    for (int r = 0; r < rows; ++r) {
        int base = r * cols;
        int all_minus = 1;
        int row_min = matrix[base];

        for (int c = 0; c < cols; ++c) {
            int v = matrix[base + c];
            if (v >= 0) {
                all_minus = 0;
            }
            if (v < row_min) {
                row_min = v;
            }
        }

        if (all_minus) {
            ++all_minus_rows;
        }

        if (cols == 1) {
            int acc = matrix[base];
            int count = 1;
            if (r > 0) {
                acc += matrix[base - cols];
                ++count;
            }
            if (r + 1 < rows) {
                acc += matrix[base + cols];
                ++count;
            }
            int smoothed = acc / count;
            out[base] = all_minus ? (smoothed - row_min) : smoothed;
            continue;
        }

        {
            int acc = matrix[base] + matrix[base + 1];
            int count = 2;
            if (r > 0) {
                acc += matrix[base - cols];
                ++count;
            }
            if (r + 1 < rows) {
                acc += matrix[base + cols];
                ++count;
            }
            int smoothed = acc / count;
            out[base] = all_minus ? (smoothed - row_min) : smoothed;
        }

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

            vint32m1_t vacc = __riscv_vle32_v_i32m1((const int32_t *)(matrix + base + c), vl);
            vint32m1_t vleft = __riscv_vle32_v_i32m1((const int32_t *)(matrix + base + c - 1), vl);
            vint32m1_t vright = __riscv_vle32_v_i32m1((const int32_t *)(matrix + base + c + 1), vl);

            vacc = __riscv_vadd_vv_i32m1(vacc, vleft, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, vright, vl);

            int count = 3;
            if (r > 0) {
                vint32m1_t vup = __riscv_vle32_v_i32m1((const int32_t *)(matrix + base - cols + c), vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, vup, vl);
                ++count;
            }
            if (r + 1 < rows) {
                vint32m1_t vdown = __riscv_vle32_v_i32m1((const int32_t *)(matrix + base + cols + c), vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, vdown, vl);
                ++count;
            }

            vint32m1_t vsmoothed = __riscv_vdiv_vx_i32m1(vacc, count, vl);
            if (all_minus) {
                vsmoothed = __riscv_vsub_vx_i32m1(vsmoothed, row_min, vl);
            }
            __riscv_vse32_v_i32m1((int32_t *)(out + base + c), vsmoothed, vl);

            c += (int)vl;
        }

        {
            int last = cols - 1;
            int acc = matrix[base + last] + matrix[base + last - 1];
            int count = 2;
            if (r > 0) {
                acc += matrix[base - cols + last];
                ++count;
            }
            if (r + 1 < rows) {
                acc += matrix[base + cols + last];
                ++count;
            }
            int smoothed = acc / count;
            out[base + last] = all_minus ? (smoothed - row_min) : smoothed;
        }
    }

    return all_minus_rows;
}
