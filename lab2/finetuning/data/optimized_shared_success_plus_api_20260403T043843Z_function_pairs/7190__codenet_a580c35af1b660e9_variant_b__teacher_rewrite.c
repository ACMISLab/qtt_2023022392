/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7190
 * Dataset record id: teacher::codenet_a580c35af1b660e9_variant_b::whitelist_strict_v1
 * sample_id: codenet_a580c35af1b660e9_variant_b
 * split: val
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
int neighborhood_sum_and_nonzero_row_check(const int *src, int *dst, int rows, int cols) {
    int is_valid = 1;

    for (int r = 0; r < rows; ++r) {
        int last_nonzero = 0;
        int has_last = 0;

        for (int c = 0; c < cols; ++c) {
            int sum = 0;
            int r0 = (r > 0) ? (r - 1) : r;
            int r1 = (r + 1 < rows) ? (r + 1) : r;
            int c0 = (c > 0) ? (c - 1) : c;
            int c1 = (c + 1 < cols) ? (c + 1) : c;

            for (int rr = r0; rr <= r1; ++rr) {
                for (int cc = c0; cc <= c1; ++cc) {
                    sum += src[rr * cols + cc];
                }
            }

            dst[r * cols + c] = sum;

            if (src[r * cols + c] != 0) {
                if (has_last && src[r * cols + c] < last_nonzero) {
                    is_valid = 0;
                }
                last_nonzero = src[r * cols + c];
                has_last = 1;
            }
        }
    }

    return is_valid;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int neighborhood_sum_and_nonzero_row_check(const int *src, int *dst, int rows, int cols) {
    int is_valid = 1;

    if (rows <= 0 || cols <= 0) {
        return is_valid;
    }

    if (src == dst) {
        for (int r = 0; r < rows; ++r) {
            int last_nonzero = 0;
            int has_last = 0;

            for (int c = 0; c < cols; ++c) {
                int sum = 0;
                int r0 = (r > 0) ? (r - 1) : r;
                int r1 = (r + 1 < rows) ? (r + 1) : r;
                int c0 = (c > 0) ? (c - 1) : c;
                int c1 = (c + 1 < cols) ? (c + 1) : c;

                for (int rr = r0; rr <= r1; ++rr) {
                    for (int cc = c0; cc <= c1; ++cc) {
                        sum += src[rr * cols + cc];
                    }
                }

                dst[r * cols + c] = sum;

                if (src[r * cols + c] != 0) {
                    if (has_last && src[r * cols + c] < last_nonzero) {
                        is_valid = 0;
                    }
                    last_nonzero = src[r * cols + c];
                    has_last = 1;
                }
            }
        }
        return is_valid;
    }

    for (int r = 0; r < rows; ++r) {
        int last_nonzero = 0;
        int has_last = 0;
        const int *row_src = src + r * cols;
        int *row_dst = dst + r * cols;

        for (int c = 0; c < cols; ++c) {
            int v = row_src[c];
            if (v != 0) {
                if (has_last && v < last_nonzero) {
                    is_valid = 0;
                }
                last_nonzero = v;
                has_last = 1;
            }
        }

        int r0 = (r > 0) ? (r - 1) : r;
        int r1 = (r + 1 < rows) ? (r + 1) : r;

        if (cols == 1) {
            int sum = 0;
            for (int rr = r0; rr <= r1; ++rr) {
                sum += src[rr * cols];
            }
            row_dst[0] = sum;
            continue;
        }

        {
            int sum = 0;
            int c = 0;
            int c0 = 0;
            int c1 = 1;
            for (int rr = r0; rr <= r1; ++rr) {
                const int *s = src + rr * cols;
                for (int cc = c0; cc <= c1; ++cc) {
                    sum += s[cc];
                }
            }
            row_dst[c] = sum;
        }

        int c = 1;
        int interior_end = cols - 1;
        while (c < interior_end) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c));
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);

            for (int rr = r0; rr <= r1; ++rr) {
                const int *base = src + rr * cols + c;
                vint32m1_t vleft = __riscv_vle32_v_i32m1((const int32_t *)(base - 1), vl);
                vint32m1_t vmid = __riscv_vle32_v_i32m1((const int32_t *)base, vl);
                vint32m1_t vright = __riscv_vle32_v_i32m1((const int32_t *)(base + 1), vl);
                vint32m1_t vtmp = __riscv_vadd_vv_i32m1(vleft, vmid, vl);
                vtmp = __riscv_vadd_vv_i32m1(vtmp, vright, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, vtmp, vl);
            }

            __riscv_vse32_v_i32m1((int32_t *)(row_dst + c), vacc, vl);
            c += (int)vl;
        }

        {
            int sum = 0;
            int c_last = cols - 1;
            int c0 = cols - 2;
            int c1 = cols - 1;
            for (int rr = r0; rr <= r1; ++rr) {
                const int *s = src + rr * cols;
                for (int cc = c0; cc <= c1; ++cc) {
                    sum += s[cc];
                }
            }
            row_dst[c_last] = sum;
        }
    }

    return is_valid;
}
