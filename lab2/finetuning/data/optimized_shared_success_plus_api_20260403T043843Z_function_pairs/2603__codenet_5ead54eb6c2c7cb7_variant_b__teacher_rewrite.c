/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2603
 * Dataset record id: teacher::codenet_5ead54eb6c2c7cb7_variant_b::grounded_direct_v1
 * sample_id: codenet_5ead54eb6c2c7cb7_variant_b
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
void matrix_neighbor_digit_sum(const int *src, int rows, int cols, int *dst) {
    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int sum = 0;
            int dr = -1;
            while (dr <= 1) {
                int rr = r + dr;
                if (rr >= 0 && rr < rows) {
                    int dc = -1;
                    while (dc <= 1) {
                        int cc = c + dc;
                        if (cc >= 0 && cc < cols) {
                            long long v = src[rr * cols + cc];
                            if (v < 0) {
                                v = -v;
                            }
                            int digits = 1;
                            while (v >= 10) {
                                v /= 10;
                                digits++;
                            }
                            sum += digits;
                        }
                        dc++;
                    }
                }
                dr++;
            }
            dst[r * cols + c] = sum;
            c++;
        }
        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void matrix_neighbor_digit_sum(const int *src, int rows, int cols, int *dst)
{
    const int32_t *src32 = (const int32_t *)src;
    int32_t *dst32 = (int32_t *)dst;

    if (rows <= 0 || cols <= 0) {
        return;
    }

    if (rows < 3 || cols < 3) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                int sum = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    if ((unsigned)rr >= (unsigned)rows) {
                        continue;
                    }
                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = c + dc;
                        if ((unsigned)cc >= (unsigned)cols) {
                            continue;
                        }
                        int v = src32[rr * cols + cc];
                        unsigned int mag = (unsigned int)v;
                        if (v < 0) {
                            mag = 0u - mag;
                        }
                        int digits = 1;
                        digits += (mag >= 10u);
                        digits += (mag >= 100u);
                        digits += (mag >= 1000u);
                        digits += (mag >= 10000u);
                        digits += (mag >= 100000u);
                        digits += (mag >= 1000000u);
                        digits += (mag >= 10000000u);
                        digits += (mag >= 100000000u);
                        digits += (mag >= 1000000000u);
                        sum += digits;
                    }
                }
                dst32[r * cols + c] = sum;
            }
        }
        return;
    }

    for (int r = 0; r < rows; ++r) {
        if (r == 0 || r == rows - 1) {
            for (int c = 0; c < cols; ++c) {
                int sum = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    if (rr < 0 || rr >= rows) continue;
                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = c + dc;
                        if (cc < 0 || cc >= cols) continue;
                        int v = src32[rr * cols + cc];
                        unsigned int mag = (unsigned int)v;
                        if (v < 0) {
                            mag = 0u - mag;
                        }
                        int digits = 1;
                        digits += (mag >= 10u);
                        digits += (mag >= 100u);
                        digits += (mag >= 1000u);
                        digits += (mag >= 10000u);
                        digits += (mag >= 100000u);
                        digits += (mag >= 1000000u);
                        digits += (mag >= 10000000u);
                        digits += (mag >= 100000000u);
                        digits += (mag >= 1000000000u);
                        sum += digits;
                    }
                }
                dst32[r * cols + c] = sum;
            }
            continue;
        }

        int sum_left = 0;
        for (int dr = -1; dr <= 1; ++dr) {
            int rr = r + dr;
            for (int cc = 0; cc <= 1; ++cc) {
                int v = src32[rr * cols + cc];
                unsigned int mag = (unsigned int)v;
                if (v < 0) {
                    mag = 0u - mag;
                }
                int digits = 1;
                digits += (mag >= 10u);
                digits += (mag >= 100u);
                digits += (mag >= 1000u);
                digits += (mag >= 10000u);
                digits += (mag >= 100000u);
                digits += (mag >= 1000000u);
                digits += (mag >= 10000000u);
                digits += (mag >= 100000000u);
                digits += (mag >= 1000000000u);
                sum_left += digits;
            }
        }
        dst32[r * cols] = sum_left;

        const int32_t *row_m1 = src32 + (r - 1) * cols;
        const int32_t *row_0 = src32 + r * cols;
        const int32_t *row_p1 = src32 + (r + 1) * cols;

        int c = 1;
        while (c < cols - 1) {
            int remaining = (cols - 1) - c;
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

            vint32m1_t v00 = __riscv_vle32_v_i32m1(row_m1 + (c - 1), vl);
            vint32m1_t v01 = __riscv_vle32_v_i32m1(row_m1 + c, vl);
            vint32m1_t v02 = __riscv_vle32_v_i32m1(row_m1 + (c + 1), vl);
            vint32m1_t v10 = __riscv_vle32_v_i32m1(row_0 + (c - 1), vl);
            vint32m1_t v11 = __riscv_vle32_v_i32m1(row_0 + c, vl);
            vint32m1_t v12 = __riscv_vle32_v_i32m1(row_0 + (c + 1), vl);
            vint32m1_t v20 = __riscv_vle32_v_i32m1(row_p1 + (c - 1), vl);
            vint32m1_t v21 = __riscv_vle32_v_i32m1(row_p1 + c, vl);
            vint32m1_t v22 = __riscv_vle32_v_i32m1(row_p1 + (c + 1), vl);

            vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);

            {
                vint32m1_t vx = v00;
                vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vx, 0, vl);
                vuint32m1_t vu = __riscv_vreinterpret_v_i32m1_u32m1(vx);
                vuint32m1_t vmag_neg = __riscv_vrsub_vx_u32m1(vu, 0u, vl);
                vuint32m1_t vmag = __riscv_vmerge_vvm_u32m1(vu, vmag_neg, mneg, vl);
                vint32m1_t vd = __riscv_vmv_v_x_i32m1(1, vl);
                vbool32_t m;
                vint32m1_t vd_inc;
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 10u, vl);
                vd_inc = __riscv_vadd_vx_i32m1(vd, 1, vl);
                vd = __riscv_vmerge_vvm_i32m1(vd, vd_inc, m, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 100u, vl);
                vd_inc = __riscv_vadd_vx_i32m1(vd, 1, vl);
                vd = __riscv_vmerge_vvm_i32m1(vd, vd_inc, m, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 1000u, vl);
                vd_inc = __riscv_vadd_vx_i32m1(vd, 1, vl);
                vd = __riscv_vmerge_vvm_i32m1(vd, vd_inc, m, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 10000u, vl);
                vd_inc = __riscv_vadd_vx_i32m1(vd, 1, vl);
                vd = __riscv_vmerge_vvm_i32m1(vd, vd_inc, m, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 100000u, vl);
                vd_inc = __riscv_vadd_vx_i32m1(vd, 1, vl);
                vd = __riscv_vmerge_vvm_i32m1(vd, vd_inc, m, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 1000000u, vl);
                vd_inc = __riscv_vadd_vx_i32m1(vd, 1, vl);
                vd = __riscv_vmerge_vvm_i32m1(vd, vd_inc, m, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 10000000u, vl);
                vd_inc = __riscv_vadd_vx_i32m1(vd, 1, vl);
                vd = __riscv_vmerge_vvm_i32m1(vd, vd_inc, m, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 100000000u, vl);
                vd_inc = __riscv_vadd_vx_i32m1(vd, 1, vl);
                vd = __riscv_vmerge_vvm_i32m1(vd, vd_inc, m, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 1000000000u, vl);
                vd_inc = __riscv_vadd_vx_i32m1(vd, 1, vl);
                vd = __riscv_vmerge_vvm_i32m1(vd, vd_inc, m, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vd, vl);
            }
            {
                vint32m1_t vx = v01;
                vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vx, 0, vl);
                vuint32m1_t vu = __riscv_vreinterpret_v_i32m1_u32m1(vx);
                vuint32m1_t vmag_neg = __riscv_vrsub_vx_u32m1(vu, 0u, vl);
                vuint32m1_t vmag = __riscv_vmerge_vvm_u32m1(vu, vmag_neg, mneg, vl);
                vint32m1_t vd = __riscv_vmv_v_x_i32m1(1, vl);
                vbool32_t m;
                vint32m1_t vd_inc;
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 10u, vl);
                vd_inc = __riscv_vadd_vx_i32m1(vd, 1, vl);
                vd = __riscv_vmerge_vvm_i32m1(vd, vd_inc, m, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 100u, vl);
                vd_inc = __riscv_vadd_vx_i32m1(vd, 1, vl);
                vd = __riscv_vmerge_vvm_i32m1(vd, vd_inc, m, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 1000u, vl);
                vd_inc = __riscv_vadd_vx_i32m1(vd, 1, vl);
                vd = __riscv_vmerge_vvm_i32m1(vd, vd_inc, m, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 10000u, vl);
                vd_inc = __riscv_vadd_vx_i32m1(vd, 1, vl);
                vd = __riscv_vmerge_vvm_i32m1(vd, vd_inc, m, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 100000u, vl);
                vd_inc = __riscv_vadd_vx_i32m1(vd, 1, vl);
                vd = __riscv_vmerge_vvm_i32m1(vd, vd_inc, m, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 1000000u, vl);
                vd_inc = __riscv_vadd_vx_i32m1(vd, 1, vl);
                vd = __riscv_vmerge_vvm_i32m1(vd, vd_inc, m, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 10000000u, vl);
                vd_inc = __riscv_vadd_vx_i32m1(vd, 1, vl);
                vd = __riscv_vmerge_vvm_i32m1(vd, vd_inc, m, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 100000000u, vl);
                vd_inc = __riscv_vadd_vx_i32m1(vd, 1, vl);
                vd = __riscv_vmerge_vvm_i32m1(vd, vd_inc, m, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 1000000000u, vl);
                vd_inc = __riscv_vadd_vx_i32m1(vd, 1, vl);
                vd = __riscv_vmerge_vvm_i32m1(vd, vd_inc, m, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vd, vl);
            }
            {
                vint32m1_t vx = v02;
                vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vx, 0, vl);
                vuint32m1_t vu = __riscv_vreinterpret_v_i32m1_u32m1(vx);
                vuint32m1_t vmag_neg = __riscv_vrsub_vx_u32m1(vu, 0u, vl);
                vuint32m1_t vmag = __riscv_vmerge_vvm_u32m1(vu, vmag_neg, mneg, vl);
                vint32m1_t vd = __riscv_vmv_v_x_i32m1(1, vl);
                vbool32_t m;
                vint32m1_t vd_inc;
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 10u, vl);
                vd_inc = __riscv_vadd_vx_i32m1(vd, 1, vl);
                vd = __riscv_vmerge_vvm_i32m1(vd, vd_inc, m, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 100u, vl);
                vd_inc = __riscv_vadd_vx_i32m1(vd, 1, vl);
                vd = __riscv_vmerge_vvm_i32m1(vd, vd_inc, m, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 1000u, vl);
                vd_inc = __riscv_vadd_vx_i32m1(vd, 1, vl);
                vd = __riscv_vmerge_vvm_i32m1(vd, vd_inc, m, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 10000u, vl);
                vd_inc = __riscv_vadd_vx_i32m1(vd, 1, vl);
                vd = __riscv_vmerge_vvm_i32m1(vd, vd_inc, m, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 100000u, vl);
                vd_inc = __riscv_vadd_vx_i32m1(vd, 1, vl);
                vd = __riscv_vmerge_vvm_i32m1(vd, vd_inc, m, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 1000000u, vl);
                vd_inc = __riscv_vadd_vx_i32m1(vd, 1, vl);
                vd = __riscv_vmerge_vvm_i32m1(vd, vd_inc, m, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 10000000u, vl);
                vd_inc = __riscv_vadd_vx_i32m1(vd, 1, vl);
                vd = __riscv_vmerge_vvm_i32m1(vd, vd_inc, m, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 100000000u, vl);
                vd_inc = __riscv_vadd_vx_i32m1(vd, 1, vl);
                vd = __riscv_vmerge_vvm_i32m1(vd, vd_inc, m, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 1000000000u, vl);
                vd_inc = __riscv_vadd_vx_i32m1(vd, 1, vl);
                vd = __riscv_vmerge_vvm_i32m1(vd, vd_inc, m, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vd, vl);
            }
            {
                vint32m1_t vx = v10;
                vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vx, 0, vl);
                vuint32m1_t vu = __riscv_vreinterpret_v_i32m1_u32m1(vx);
                vuint32m1_t vmag_neg = __riscv_vrsub_vx_u32m1(vu, 0u, vl);
                vuint32m1_t vmag = __riscv_vmerge_vvm_u32m1(vu, vmag_neg, mneg, vl);
                vint32m1_t vd = __riscv_vmv_v_x_i32m1(1, vl);
                vbool32_t m;
                vint32m1_t vd_inc;
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 10u, vl);
                vd_inc = __riscv_vadd_vx_i32m1(vd, 1, vl);
                vd = __riscv_vmerge_vvm_i32m1(vd, vd_inc, m, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 100u, vl);
                vd_inc = __riscv_vadd_vx_i32m1(vd, 1, vl);
                vd = __riscv_vmerge_vvm_i32m1(vd, vd_inc, m, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 1000u, vl);
                vd_inc = __riscv_vadd_vx_i32m1(vd, 1, vl);
                vd = __riscv_vmerge_vvm_i32m1(vd, vd_inc, m, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 10000u, vl);
                vd_inc = __riscv_vadd_vx_i32m1(vd, 1, vl);
                vd = __riscv_vmerge_vvm_i32m1(vd, vd_inc, m, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 100000u, vl);
                vd_inc = __riscv_vadd_vx_i32m1(vd, 1, vl);
                vd = __riscv_vmerge_vvm_i32m1(vd, vd_inc, m, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 1000000u, vl);
                vd_inc = __riscv_vadd_vx_i32m1(vd, 1, vl);
                vd = __riscv_vmerge_vvm_i32m1(vd, vd_inc, m, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 10000000u, vl);
                vd_inc = __riscv_vadd_vx_i32m1(vd, 1, vl);
                vd = __riscv_vmerge_vvm_i32m1(vd, vd_inc, m, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 100000000u, vl);
                vd_inc = __riscv_vadd_vx_i32m1(vd, 1, vl);
                vd = __riscv_vmerge_vvm_i32m1(vd, vd_inc, m, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 1000000000u, vl);
                vd_inc = __riscv_vadd_vx_i32m1(vd, 1, vl);
                vd = __riscv_vmerge_vvm_i32m1(vd, vd_inc, m, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vd, vl);
            }
            {
                vint32m1_t vx = v11;
                vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vx, 0, vl);
                vuint32m1_t vu = __riscv_vreinterpret_v_i32m1_u32m1(vx);
                vuint32m1_t vmag_neg = __riscv_vrsub_vx_u32m1(vu, 0u, vl);
                vuint32m1_t vmag = __riscv_vmerge_vvm_u32m1(vu, vmag_neg, mneg, vl);
                vint32m1_t vd = __riscv_vmv_v_x_i32m1(1, vl);
                vbool32_t m;
                vint32m1_t vd_inc;
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 10u, vl);
                vd_inc = __riscv_vadd_vx_i32m1(vd, 1, vl);
                vd = __riscv_vmerge_vvm_i32m1(vd, vd_inc, m, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 100u, vl);
                vd_inc = __riscv_vadd_vx_i32m1(vd, 1, vl);
                vd = __riscv_vmerge_vvm_i32m1(vd, vd_inc, m, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 1000u, vl);
                vd_inc = __riscv_vadd_vx_i32m1(vd, 1, vl);
                vd = __riscv_vmerge_vvm_i32m1(vd, vd_inc, m, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 10000u, vl);
                vd_inc = __riscv_vadd_vx_i32m1(vd, 1, vl);
                vd = __riscv_vmerge_vvm_i32m1(vd, vd_inc, m, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 100000u, vl);
                vd_inc = __riscv_vadd_vx_i32m1(vd, 1, vl);
                vd = __riscv_vmerge_vvm_i32m1(vd, vd_inc, m, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 1000000u, vl);
                vd_inc = __riscv_vadd_vx_i32m1(vd, 1, vl);
                vd = __riscv_vmerge_vvm_i32m1(vd, vd_inc, m, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 10000000u, vl);
                vd_inc = __riscv_vadd_vx_i32m1(vd, 1, vl);
                vd = __riscv_vmerge_vvm_i32m1(vd, vd_inc, m, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 100000000u, vl);
                vd_inc = __riscv_vadd_vx_i32m1(vd, 1, vl);
                vd = __riscv_vmerge_vvm_i32m1(vd, vd_inc, m, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 1000000000u, vl);
                vd_inc = __riscv_vadd_vx_i32m1(vd, 1, vl);
                vd = __riscv_vmerge_vvm_i32m1(vd, vd_inc, m, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vd, vl);
            }
            {
                vint32m1_t vx = v12;
                vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vx, 0, vl);
                vuint32m1_t vu = __riscv_vreinterpret_v_i32m1_u32m1(vx);
                vuint32m1_t vmag_neg = __riscv_vrsub_vx_u32m1(vu, 0u, vl);
                vuint32m1_t vmag = __riscv_vmerge_vvm_u32m1(vu, vmag_neg, mneg, vl);
                vint32m1_t vd = __riscv_vmv_v_x_i32m1(1, vl);
                vbool32_t m;
                vint32m1_t vd_inc;
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 10u, vl);
                vd_inc = __riscv_vadd_vx_i32m1(vd, 1, vl);
                vd = __riscv_vmerge_vvm_i32m1(vd, vd_inc, m, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 100u, vl);
                vd_inc = __riscv_vadd_vx_i32m1(vd, 1, vl);
                vd = __riscv_vmerge_vvm_i32m1(vd, vd_inc, m, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 1000u, vl);
                vd_inc = __riscv_vadd_vx_i32m1(vd, 1, vl);
                vd = __riscv_vmerge_vvm_i32m1(vd, vd_inc, m, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 10000u, vl);
                vd_inc = __riscv_vadd_vx_i32m1(vd, 1, vl);
                vd = __riscv_vmerge_vvm_i32m1(vd, vd_inc, m, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 100000u, vl);
                vd_inc = __riscv_vadd_vx_i32m1(vd, 1, vl);
                vd = __riscv_vmerge_vvm_i32m1(vd, vd_inc, m, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 1000000u, vl);
                vd_inc = __riscv_vadd_vx_i32m1(vd, 1, vl);
                vd = __riscv_vmerge_vvm_i32m1(vd, vd_inc, m, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 10000000u, vl);
                vd_inc = __riscv_vadd_vx_i32m1(vd, 1, vl);
                vd = __riscv_vmerge_vvm_i32m1(vd, vd_inc, m, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 100000000u, vl);
                vd_inc = __riscv_vadd_vx_i32m1(vd, 1, vl);
                vd = __riscv_vmerge_vvm_i32m1(vd, vd_inc, m, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 1000000000u, vl);
                vd_inc = __riscv_vadd_vx_i32m1(vd, 1, vl);
                vd = __riscv_vmerge_vvm_i32m1(vd, vd_inc, m, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vd, vl);
            }
            {
                vint32m1_t vx = v20;
                vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vx, 0, vl);
                vuint32m1_t vu = __riscv_vreinterpret_v_i32m1_u32m1(vx);
                vuint32m1_t vmag_neg = __riscv_vrsub_vx_u32m1(vu, 0u, vl);
                vuint32m1_t vmag = __riscv_vmerge_vvm_u32m1(vu, vmag_neg, mneg, vl);
                vint32m1_t vd = __riscv_vmv_v_x_i32m1(1, vl);
                vbool32_t m;
                vint32m1_t vd_inc;
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 10u, vl);
                vd_inc = __riscv_vadd_vx_i32m1(vd, 1, vl);
                vd = __riscv_vmerge_vvm_i32m1(vd, vd_inc, m, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 100u, vl);
                vd_inc = __riscv_vadd_vx_i32m1(vd, 1, vl);
                vd = __riscv_vmerge_vvm_i32m1(vd, vd_inc, m, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 1000u, vl);
                vd_inc = __riscv_vadd_vx_i32m1(vd, 1, vl);
                vd = __riscv_vmerge_vvm_i32m1(vd, vd_inc, m, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 10000u, vl);
                vd_inc = __riscv_vadd_vx_i32m1(vd, 1, vl);
                vd = __riscv_vmerge_vvm_i32m1(vd, vd_inc, m, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 100000u, vl);
                vd_inc = __riscv_vadd_vx_i32m1(vd, 1, vl);
                vd = __riscv_vmerge_vvm_i32m1(vd, vd_inc, m, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 1000000u, vl);
                vd_inc = __riscv_vadd_vx_i32m1(vd, 1, vl);
                vd = __riscv_vmerge_vvm_i32m1(vd, vd_inc, m, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 10000000u, vl);
                vd_inc = __riscv_vadd_vx_i32m1(vd, 1, vl);
                vd = __riscv_vmerge_vvm_i32m1(vd, vd_inc, m, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 100000000u, vl);
                vd_inc = __riscv_vadd_vx_i32m1(vd, 1, vl);
                vd = __riscv_vmerge_vvm_i32m1(vd, vd_inc, m, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 1000000000u, vl);
                vd_inc = __riscv_vadd_vx_i32m1(vd, 1, vl);
                vd = __riscv_vmerge_vvm_i32m1(vd, vd_inc, m, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vd, vl);
            }
            {
                vint32m1_t vx = v21;
                vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vx, 0, vl);
                vuint32m1_t vu = __riscv_vreinterpret_v_i32m1_u32m1(vx);
                vuint32m1_t vmag_neg = __riscv_vrsub_vx_u32m1(vu, 0u, vl);
                vuint32m1_t vmag = __riscv_vmerge_vvm_u32m1(vu, vmag_neg, mneg, vl);
                vint32m1_t vd = __riscv_vmv_v_x_i32m1(1, vl);
                vbool32_t m;
                vint32m1_t vd_inc;
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 10u, vl);
                vd_inc = __riscv_vadd_vx_i32m1(vd, 1, vl);
                vd = __riscv_vmerge_vvm_i32m1(vd, vd_inc, m, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 100u, vl);
                vd_inc = __riscv_vadd_vx_i32m1(vd, 1, vl);
                vd = __riscv_vmerge_vvm_i32m1(vd, vd_inc, m, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 1000u, vl);
                vd_inc = __riscv_vadd_vx_i32m1(vd, 1, vl);
                vd = __riscv_vmerge_vvm_i32m1(vd, vd_inc, m, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 10000u, vl);
                vd_inc = __riscv_vadd_vx_i32m1(vd, 1, vl);
                vd = __riscv_vmerge_vvm_i32m1(vd, vd_inc, m, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 100000u, vl);
                vd_inc = __riscv_vadd_vx_i32m1(vd, 1, vl);
                vd = __riscv_vmerge_vvm_i32m1(vd, vd_inc, m, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 1000000u, vl);
                vd_inc = __riscv_vadd_vx_i32m1(vd, 1, vl);
                vd = __riscv_vmerge_vvm_i32m1(vd, vd_inc, m, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 10000000u, vl);
                vd_inc = __riscv_vadd_vx_i32m1(vd, 1, vl);
                vd = __riscv_vmerge_vvm_i32m1(vd, vd_inc, m, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 100000000u, vl);
                vd_inc = __riscv_vadd_vx_i32m1(vd, 1, vl);
                vd = __riscv_vmerge_vvm_i32m1(vd, vd_inc, m, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 1000000000u, vl);
                vd_inc = __riscv_vadd_vx_i32m1(vd, 1, vl);
                vd = __riscv_vmerge_vvm_i32m1(vd, vd_inc, m, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vd, vl);
            }
            {
                vint32m1_t vx = v22;
                vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vx, 0, vl);
                vuint32m1_t vu = __riscv_vreinterpret_v_i32m1_u32m1(vx);
                vuint32m1_t vmag_neg = __riscv_vrsub_vx_u32m1(vu, 0u, vl);
                vuint32m1_t vmag = __riscv_vmerge_vvm_u32m1(vu, vmag_neg, mneg, vl);
                vint32m1_t vd = __riscv_vmv_v_x_i32m1(1, vl);
                vbool32_t m;
                vint32m1_t vd_inc;
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 10u, vl);
                vd_inc = __riscv_vadd_vx_i32m1(vd, 1, vl);
                vd = __riscv_vmerge_vvm_i32m1(vd, vd_inc, m, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 100u, vl);
                vd_inc = __riscv_vadd_vx_i32m1(vd, 1, vl);
                vd = __riscv_vmerge_vvm_i32m1(vd, vd_inc, m, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 1000u, vl);
                vd_inc = __riscv_vadd_vx_i32m1(vd, 1, vl);
                vd = __riscv_vmerge_vvm_i32m1(vd, vd_inc, m, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 10000u, vl);
                vd_inc = __riscv_vadd_vx_i32m1(vd, 1, vl);
                vd = __riscv_vmerge_vvm_i32m1(vd, vd_inc, m, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 100000u, vl);
                vd_inc = __riscv_vadd_vx_i32m1(vd, 1, vl);
                vd = __riscv_vmerge_vvm_i32m1(vd, vd_inc, m, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 1000000u, vl);
                vd_inc = __riscv_vadd_vx_i32m1(vd, 1, vl);
                vd = __riscv_vmerge_vvm_i32m1(vd, vd_inc, m, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 10000000u, vl);
                vd_inc = __riscv_vadd_vx_i32m1(vd, 1, vl);
                vd = __riscv_vmerge_vvm_i32m1(vd, vd_inc, m, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 100000000u, vl);
                vd_inc = __riscv_vadd_vx_i32m1(vd, 1, vl);
                vd = __riscv_vmerge_vvm_i32m1(vd, vd_inc, m, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 1000000000u, vl);
                vd_inc = __riscv_vadd_vx_i32m1(vd, 1, vl);
                vd = __riscv_vmerge_vvm_i32m1(vd, vd_inc, m, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vd, vl);
            }

            __riscv_vse32_v_i32m1(dst32 + r * cols + c, vsum, vl);
            c += (int)vl;
        }

        int sum_right = 0;
        int c_right = cols - 1;
        for (int dr = -1; dr <= 1; ++dr) {
            int rr = r + dr;
            for (int cc = cols - 2; cc <= cols - 1; ++cc) {
                int v = src32[rr * cols + cc];
                unsigned int mag = (unsigned int)v;
                if (v < 0) {
                    mag = 0u - mag;
                }
                int digits = 1;
                digits += (mag >= 10u);
                digits += (mag >= 100u);
                digits += (mag >= 1000u);
                digits += (mag >= 10000u);
                digits += (mag >= 100000u);
                digits += (mag >= 1000000u);
                digits += (mag >= 10000000u);
                digits += (mag >= 100000000u);
                digits += (mag >= 1000000000u);
                sum_right += digits;
            }
        }
        dst32[r * cols + c_right] = sum_right;
    }
}
