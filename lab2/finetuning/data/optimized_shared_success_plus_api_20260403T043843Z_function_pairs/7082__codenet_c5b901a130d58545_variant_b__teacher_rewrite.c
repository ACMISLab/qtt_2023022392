/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7082
 * Dataset record id: teacher::codenet_c5b901a130d58545_variant_b::grounded_direct_v1
 * sample_id: codenet_c5b901a130d58545_variant_b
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
void matrix_local_factor_accumulate(const int *matrix, int rows, int cols, int *out) {
    int r, c, dr, dc;

    for (r = 0; r < rows; ++r) {
        for (c = 0; c < cols; ++c) {
            int acc = 0;

            for (dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }

                for (dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }

                    int v = matrix[rr * cols + cc];
                    if (v < 0) {
                        v = -v;
                    }
                    if (v < 2) {
                        continue;
                    }

                    while ((v % 2) == 0) {
                        acc += 2;
                        v /= 2;
                    }

                    for (int i = 3; i <= v / i; i += 2) {
                        while ((v % i) == 0) {
                            acc += i;
                            v /= i;
                        }
                    }

                    if (v != 1) {
                        acc += v;
                    }
                }
            }

            out[r * cols + c] = acc;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void matrix_local_factor_accumulate(const int *matrix, int rows, int cols, int *out)
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    int row_prev[cols];
    int row_curr[cols];
    int row_next[cols];

    for (int r = 0; r < rows; ++r) {
        int *dst_rows[3] = { row_prev, row_curr, row_next };
        int rr_vals[3] = { r - 1, r, r + 1 };

        for (int t = 0; t < 3; ++t) {
            int rr = rr_vals[t];
            if (rr < 0 || rr >= rows) {
                continue;
            }

            const int *src = matrix + rr * cols;
            int *dst = dst_rows[t];

            for (int c = 0; c < cols; ++c) {
                int v = src[c];
                int acc = 0;

                if (v < 0) {
                    v = -v;
                }
                if (v >= 2) {
                    while ((v % 2) == 0) {
                        acc += 2;
                        v /= 2;
                    }

                    for (int i = 3; i <= v / i; i += 2) {
                        while ((v % i) == 0) {
                            acc += i;
                            v /= i;
                        }
                    }

                    if (v != 1) {
                        acc += v;
                    }
                }

                dst[c] = acc;
            }
        }

        int *out_row = out + r * cols;
        int idx = 0;
        while (idx < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - idx));
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(out_row + idx, vzero, vl);
            idx += (int)vl;
        }

        const int *rows_buf[3];
        rows_buf[0] = (r - 1 >= 0) ? row_prev : (const int *)0;
        rows_buf[1] = row_curr;
        rows_buf[2] = (r + 1 < rows) ? row_next : (const int *)0;

        const int len = cols - 1;
        for (int k = 0; k < 3; ++k) {
            const int *buf = rows_buf[k];
            if (!buf) {
                continue;
            }

            if (len > 0) {
                idx = 0;
                while (idx < len) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(len - idx));
                    vint32m1_t vdst = __riscv_vle32_v_i32m1(out_row + 1 + idx, vl);
                    vint32m1_t vsrc = __riscv_vle32_v_i32m1(buf + idx, vl);
                    vdst = __riscv_vadd_vv_i32m1(vdst, vsrc, vl);
                    __riscv_vse32_v_i32m1(out_row + 1 + idx, vdst, vl);
                    idx += (int)vl;
                }
            }

            idx = 0;
            while (idx < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - idx));
                vint32m1_t vdst = __riscv_vle32_v_i32m1(out_row + idx, vl);
                vint32m1_t vsrc = __riscv_vle32_v_i32m1(buf + idx, vl);
                vdst = __riscv_vadd_vv_i32m1(vdst, vsrc, vl);
                __riscv_vse32_v_i32m1(out_row + idx, vdst, vl);
                idx += (int)vl;
            }

            if (len > 0) {
                idx = 0;
                while (idx < len) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(len - idx));
                    vint32m1_t vdst = __riscv_vle32_v_i32m1(out_row + idx, vl);
                    vint32m1_t vsrc = __riscv_vle32_v_i32m1(buf + 1 + idx, vl);
                    vdst = __riscv_vadd_vv_i32m1(vdst, vsrc, vl);
                    __riscv_vse32_v_i32m1(out_row + idx, vdst, vl);
                    idx += (int)vl;
                }
            }
        }
    }
}
