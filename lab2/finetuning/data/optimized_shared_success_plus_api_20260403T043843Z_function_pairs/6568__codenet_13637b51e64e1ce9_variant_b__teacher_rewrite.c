/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6568
 * Dataset record id: teacher::codenet_13637b51e64e1ce9_variant_b::typed_lane_retry_v1
 * sample_id: codenet_13637b51e64e1ce9_variant_b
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
int prune_and_blur_matrix(const int *src, int rows, int cols, unsigned char *active, int *dst) {
    if (!src || !active || !dst || rows <= 0 || cols <= 0) {
        return 0;
    }

    int pivot_count = 0;
    int diag_limit = (rows < cols) ? rows : cols;

    for (int k = 2; k < diag_limit; ++k) {
        int pivot_idx = k * cols + k;
        if (active[pivot_idx]) {
            for (int r = k * 2; r < rows; r += k) {
                int row_base = r * cols;
                for (int c = k; c < cols; c += k) {
                    active[row_base + c] = 0;
                }
            }
            pivot_count++;
        }
    }

    for (int r = 0; r < rows; ++r) {
        int r0 = (r > 0) ? (r - 1) : r;
        int r1 = (r + 1 < rows) ? (r + 1) : r;

        for (int c = 0; c < cols; ++c) {
            int idx = r * cols + c;
            if (!active[idx]) {
                dst[idx] = 0;
                continue;
            }

            int c0 = (c > 0) ? (c - 1) : c;
            int c1 = (c + 1 < cols) ? (c + 1) : c;
            int sum = 0;

            for (int rr = r0; rr <= r1; ++rr) {
                int off = rr * cols;
                for (int cc = c0; cc <= c1; ++cc) {
                    sum += src[off + cc];
                }
            }

            dst[idx] = sum;
        }
    }

    return pivot_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int prune_and_blur_matrix(const int *src, int rows, int cols, unsigned char *active, int *dst)
{
    if (!src || !active || !dst || rows <= 0 || cols <= 0) {
        return 0;
    }

    int pivot_count = 0;
    int diag_limit = (rows < cols) ? rows : cols;

    for (int k = 2; k < diag_limit; ++k) {
        int pivot_idx = k * cols + k;
        if (active[pivot_idx]) {
            for (int r = k * 2; r < rows; r += k) {
                int row_base = r * cols;
                for (int c = k; c < cols; c += k) {
                    active[row_base + c] = 0;
                }
            }
            pivot_count++;
        }
    }

    for (int r = 0; r < rows; ++r) {
        int row_base = r * cols;

        if (r > 0 && r + 1 < rows && cols > 2) {
            int c = 0;
            {
                int idx = row_base + c;
                if (!active[idx]) {
                    dst[idx] = 0;
                } else {
                    int c0 = 0;
                    int c1 = 1;
                    int sum = 0;
                    for (int rr = r - 1; rr <= r + 1; ++rr) {
                        int off = rr * cols;
                        for (int cc = c0; cc <= c1; ++cc) {
                            sum += src[off + cc];
                        }
                    }
                    dst[idx] = sum;
                }
            }

            c = 1;
            while (c < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

                int off0 = (r - 1) * cols;
                int off1 = r * cols;
                int off2 = (r + 1) * cols;

                vint32m1_t acc = __riscv_vmv_v_x_i32m1(0, vl);

                vint32m1_t a0 = __riscv_vle32_v_i32m1(src + off0 + c - 1, vl);
                vint32m1_t b0 = __riscv_vle32_v_i32m1(src + off0 + c, vl);
                vint32m1_t d0 = __riscv_vle32_v_i32m1(src + off0 + c + 1, vl);
                vint32m1_t s0 = __riscv_vadd_vv_i32m1(a0, b0, vl);
                s0 = __riscv_vadd_vv_i32m1(s0, d0, vl);
                acc = __riscv_vadd_vv_i32m1(acc, s0, vl);

                vint32m1_t a1 = __riscv_vle32_v_i32m1(src + off1 + c - 1, vl);
                vint32m1_t b1 = __riscv_vle32_v_i32m1(src + off1 + c, vl);
                vint32m1_t d1 = __riscv_vle32_v_i32m1(src + off1 + c + 1, vl);
                vint32m1_t s1 = __riscv_vadd_vv_i32m1(a1, b1, vl);
                s1 = __riscv_vadd_vv_i32m1(s1, d1, vl);
                acc = __riscv_vadd_vv_i32m1(acc, s1, vl);

                vint32m1_t a2 = __riscv_vle32_v_i32m1(src + off2 + c - 1, vl);
                vint32m1_t b2 = __riscv_vle32_v_i32m1(src + off2 + c, vl);
                vint32m1_t d2 = __riscv_vle32_v_i32m1(src + off2 + c + 1, vl);
                vint32m1_t s2 = __riscv_vadd_vv_i32m1(a2, b2, vl);
                s2 = __riscv_vadd_vv_i32m1(s2, d2, vl);
                acc = __riscv_vadd_vv_i32m1(acc, s2, vl);

                vuint8mf4_t vactive = __riscv_vle8_v_u8mf4((const unsigned char *)(active + row_base + c), vl);
                vbool32_t mactive = __riscv_vmsne_vx_u8mf4_b32(vactive, 0, vl);
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vzero, acc, mactive, vl);
                __riscv_vse32_v_i32m1(dst + row_base + c, vout, vl);

                c += (int)vl;
            }

            {
                int idx = row_base + (cols - 1);
                if (!active[idx]) {
                    dst[idx] = 0;
                } else {
                    int c0 = cols - 2;
                    int c1 = cols - 1;
                    int sum = 0;
                    for (int rr = r - 1; rr <= r + 1; ++rr) {
                        int off = rr * cols;
                        for (int cc = c0; cc <= c1; ++cc) {
                            sum += src[off + cc];
                        }
                    }
                    dst[idx] = sum;
                }
            }
        } else {
            int r0 = (r > 0) ? (r - 1) : r;
            int r1 = (r + 1 < rows) ? (r + 1) : r;

            for (int c = 0; c < cols; ++c) {
                int idx = row_base + c;
                if (!active[idx]) {
                    dst[idx] = 0;
                    continue;
                }

                int c0 = (c > 0) ? (c - 1) : c;
                int c1 = (c + 1 < cols) ? (c + 1) : c;
                int sum = 0;

                for (int rr = r0; rr <= r1; ++rr) {
                    int off = rr * cols;
                    for (int cc = c0; cc <= c1; ++cc) {
                        sum += src[off + cc];
                    }
                }

                dst[idx] = sum;
            }
        }
    }

    return pivot_count;
}
