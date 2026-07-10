/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1913
 * Dataset record id: teacher::codenet_44a175492956d831_variant_b::grounded_direct_v1
 * sample_id: codenet_44a175492956d831_variant_b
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
void fuse_neighborhood_scan(const int *input, int rows, int cols, int in_stride, int *output, int out_stride)
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int acc = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                const int *src_row = input + rr * in_stride;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc >= 0 && cc < cols) {
                        acc += src_row[cc];
                    }
                }
            }
            output[r * out_stride + c] = acc;
        }
    }

    int max_col = cols - 1;
    for (int r = 2; r < rows; ++r) {
        int *out_row = output + r * out_stride;
        for (int j = r; j * r <= max_col; ++j) {
            out_row[j * r] = 0;
        }
    }

    for (int r = 0; r < rows; ++r) {
        int *out_row = output + r * out_stride;
        for (int c = 1; c < cols; ++c) {
            out_row[c] += out_row[c - 1];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void fuse_neighborhood_scan(const int *input, int rows, int cols, int in_stride, int *output, int out_stride)
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    const int32_t *in32 = (const int32_t *)input;
    int32_t *out32 = (int32_t *)output;

    for (int r = 0; r < rows; ++r) {
        int32_t *out_row = out32 + r * out_stride;

        if (cols > 2) {
            int c = 1;
            int interior_end = cols - 1;
            while (c < interior_end) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c));
                vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);

                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }

                    const int32_t *src_row = in32 + rr * in_stride;
                    vint32m1_t v_l = __riscv_vle32_v_i32m1(src_row + c - 1, vl);
                    vint32m1_t v_m = __riscv_vle32_v_i32m1(src_row + c, vl);
                    vint32m1_t v_r = __riscv_vle32_v_i32m1(src_row + c + 1, vl);

                    vint32m1_t v_sum = __riscv_vadd_vv_i32m1(v_l, v_m, vl);
                    v_sum = __riscv_vadd_vv_i32m1(v_sum, v_r, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, v_sum, vl);
                }

                __riscv_vse32_v_i32m1(out_row + c, vacc, vl);
                c += (int)vl;
            }
        }

        if (cols >= 1) {
            int acc = 0;
            int c0 = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                const int32_t *src_row = in32 + rr * in_stride;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c0 + dc;
                    if (cc >= 0 && cc < cols) {
                        acc += src_row[cc];
                    }
                }
            }
            out_row[c0] = acc;
        }

        if (cols >= 2) {
            int acc = 0;
            int c1 = cols - 1;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                const int32_t *src_row = in32 + rr * in_stride;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c1 + dc;
                    if (cc >= 0 && cc < cols) {
                        acc += src_row[cc];
                    }
                }
            }
            out_row[c1] = acc;
        }
    }

    int max_col = cols - 1;
    for (int r = 2; r < rows; ++r) {
        int32_t *out_row = out32 + r * out_stride;
        for (int j = r; j * r <= max_col; ++j) {
            out_row[j * r] = 0;
        }
    }

    for (int r = 0; r < rows; ++r) {
        int32_t *out_row = out32 + r * out_stride;
        for (int c = 1; c < cols; ++c) {
            out_row[c] += out_row[c - 1];
        }
    }
}
