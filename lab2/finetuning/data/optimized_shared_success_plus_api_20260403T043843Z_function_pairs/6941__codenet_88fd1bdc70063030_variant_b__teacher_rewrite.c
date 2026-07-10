/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6941
 * Dataset record id: teacher::codenet_88fd1bdc70063030_variant_b::grounded_direct_v1
 * sample_id: codenet_88fd1bdc70063030_variant_b
 * split: val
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
void accumulate_factor_neighborhood(
    const int *values,
    int value_count,
    const int *factors,
    int factor_count,
    int rows,
    int cols,
    int *grid)
{
    if (!values || !factors || !grid || value_count <= 0 || factor_count <= 0 || rows <= 0 || cols <= 0) {
        return;
    }

    int idx = 0;
    while (idx < value_count) {
        int num = values[idx];
        if (num < 0) {
            num = -num;
        }
        if (num == 0) {
            idx++;
            continue;
        }

        int fi = 0;
        while (fi < factor_count && factors[fi] != 0) {
            int f = factors[fi];
            if (f < 0) {
                f = -f;
            }
            if (f <= 1) {
                fi++;
                continue;
            }

            while (num % f == 0) {
                num /= f;

                int center_r = (idx + fi) % rows;
                int center_c = (f + idx) % cols;

                int r = center_r - 1;
                while (r <= center_r + 1) {
                    if (r >= 0 && r < rows) {
                        int c = center_c - 1;
                        while (c <= center_c + 1) {
                            if (c >= 0 && c < cols) {
                                grid[r * cols + c] += 1;
                            }
                            c++;
                        }
                    }
                    r++;
                }
            }

            if (num == 1) {
                break;
            }
            fi++;
        }

        if (num > 1) {
            int r = idx % rows;
            int c = (num + idx) % cols;
            grid[r * cols + c] += num;
        }

        idx++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void accumulate_factor_neighborhood(const int *values, int value_count, const int *factors, int factor_count, int rows,
                                    int cols, int *grid) {
    if (!values || !factors || !grid || value_count <= 0 || factor_count <= 0 || rows <= 0 || cols <= 0) {
        return;
    }

    for (int idx = 0; idx < value_count; ++idx) {
        int num = values[idx];
        if (num < 0) {
            num = -num;
        }
        if (num == 0) {
            continue;
        }

        for (int fi = 0; fi < factor_count && factors[fi] != 0; ++fi) {
            int f = factors[fi];
            if (f < 0) {
                f = -f;
            }
            if (f <= 1) {
                continue;
            }

            while (num % f == 0) {
                num /= f;

                int center_r = (idx + fi) % rows;
                int center_c = (f + idx) % cols;

                for (int r = center_r - 1; r <= center_r + 1; ++r) {
                    if ((unsigned)r >= (unsigned)rows) {
                        continue;
                    }
                    int start_c = center_c - 1;
                    if (start_c < 0) {
                        start_c = 0;
                    }
                    int end_c = center_c + 2;
                    if (end_c > cols) {
                        end_c = cols;
                    }
                    int width = end_c - start_c;
                    if (width <= 0) {
                        continue;
                    }

                    int *rowp = grid + r * cols + start_c;
                    size_t vl = __riscv_vsetvl_e32m1((size_t)width);
                    vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)rowp, vl);
                    v = __riscv_vadd_vx_i32m1(v, 1, vl);
                    __riscv_vse32_v_i32m1((int32_t *)rowp, v, vl);
                }
            }

            if (num == 1) {
                break;
            }
        }

        if (num > 1) {
            int r = idx % rows;
            int c = (num + idx) % cols;
            grid[r * cols + c] += num;
        }
    }
}
