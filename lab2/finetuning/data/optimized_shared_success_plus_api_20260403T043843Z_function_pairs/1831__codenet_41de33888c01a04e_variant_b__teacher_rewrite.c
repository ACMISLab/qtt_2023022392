/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1831
 * Dataset record id: teacher::codenet_41de33888c01a04e_variant_b::grounded_direct_v1
 * sample_id: codenet_41de33888c01a04e_variant_b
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
void neighborhood_accumulate_and_rank(const int *src, int *dst, int rows, int cols)
{
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int sum = 0;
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
                    sum += src[rr * cols + cc];
                }
            }
            dst[r * cols + c] = sum;
        }
    }

    for (int r = 0; r < rows; ++r) {
        int base = r * cols;
        int swapped = 1;
        for (int pass = 1; pass < cols && swapped; ++pass) {
            swapped = 0;
            for (int c = 0; c < cols - pass; ++c) {
                int idx = base + c;
                if (dst[idx + 1] > dst[idx]) {
                    int tmp = dst[idx];
                    dst[idx] = dst[idx + 1];
                    dst[idx + 1] = tmp;
                    swapped = 1;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void neighborhood_accumulate_and_rank(const int *src, int *dst, int rows, int cols)
{
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return;
    }

    if (rows < 3 || cols < 3) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                int sum = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }
                    int row_off = rr * cols;
                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = c + dc;
                        if (cc < 0 || cc >= cols) {
                            continue;
                        }
                        sum += src[row_off + cc];
                    }
                }
                dst[r * cols + c] = sum;
            }
        }
    } else {
        for (int r = 0; r < rows; ++r) {
            int base = r * cols;

            if (r == 0 || r == rows - 1) {
                for (int c = 0; c < cols; ++c) {
                    int sum = 0;
                    for (int dr = -1; dr <= 1; ++dr) {
                        int rr = r + dr;
                        if (rr < 0 || rr >= rows) {
                            continue;
                        }
                        int row_off = rr * cols;
                        for (int dc = -1; dc <= 1; ++dc) {
                            int cc = c + dc;
                            if (cc < 0 || cc >= cols) {
                                continue;
                            }
                            sum += src[row_off + cc];
                        }
                    }
                    dst[base + c] = sum;
                }
                continue;
            }

            {
                int c = 0;
                int sum = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    int row_off = rr * cols;
                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = c + dc;
                        if (cc < 0 || cc >= cols) {
                            continue;
                        }
                        sum += src[row_off + cc];
                    }
                }
                dst[base + c] = sum;
            }

            const int *row_m1 = src + (r - 1) * cols;
            const int *row_0 = src + r * cols;
            const int *row_p1 = src + (r + 1) * cols;

            int c = 1;
            int interior_end = cols - 2;
            while (c <= interior_end) {
                size_t vl = __riscv_vsetvl_e32m2((size_t)(interior_end - c + 1));

                vint32m2_t acc = __riscv_vle32_v_i32m2((const int32_t *)(row_m1 + c - 1), vl);
                acc = __riscv_vadd_vv_i32m2(acc, __riscv_vle32_v_i32m2((const int32_t *)(row_m1 + c), vl), vl);
                acc = __riscv_vadd_vv_i32m2(acc, __riscv_vle32_v_i32m2((const int32_t *)(row_m1 + c + 1), vl), vl);

                acc = __riscv_vadd_vv_i32m2(acc, __riscv_vle32_v_i32m2((const int32_t *)(row_0 + c - 1), vl), vl);
                acc = __riscv_vadd_vv_i32m2(acc, __riscv_vle32_v_i32m2((const int32_t *)(row_0 + c), vl), vl);
                acc = __riscv_vadd_vv_i32m2(acc, __riscv_vle32_v_i32m2((const int32_t *)(row_0 + c + 1), vl), vl);

                acc = __riscv_vadd_vv_i32m2(acc, __riscv_vle32_v_i32m2((const int32_t *)(row_p1 + c - 1), vl), vl);
                acc = __riscv_vadd_vv_i32m2(acc, __riscv_vle32_v_i32m2((const int32_t *)(row_p1 + c), vl), vl);
                acc = __riscv_vadd_vv_i32m2(acc, __riscv_vle32_v_i32m2((const int32_t *)(row_p1 + c + 1), vl), vl);

                __riscv_vse32_v_i32m2((int32_t *)(dst + base + c), acc, vl);
                c += (int)vl;
            }

            {
                int c_right = cols - 1;
                int sum = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    int row_off = rr * cols;
                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = c_right + dc;
                        if (cc < 0 || cc >= cols) {
                            continue;
                        }
                        sum += src[row_off + cc];
                    }
                }
                dst[base + c_right] = sum;
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        int base = r * cols;
        int swapped = 1;
        for (int pass = 1; pass < cols && swapped; ++pass) {
            swapped = 0;
            for (int c = 0; c < cols - pass; ++c) {
                int idx = base + c;
                if (dst[idx + 1] > dst[idx]) {
                    int tmp = dst[idx];
                    dst[idx] = dst[idx + 1];
                    dst[idx + 1] = tmp;
                    swapped = 1;
                }
            }
        }
    }
}
