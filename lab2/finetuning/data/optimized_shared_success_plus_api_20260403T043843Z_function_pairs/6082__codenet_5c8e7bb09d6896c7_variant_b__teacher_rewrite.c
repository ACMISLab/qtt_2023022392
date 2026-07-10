/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6082
 * Dataset record id: teacher::codenet_5c8e7bb09d6896c7_variant_b::whitelist_strict_v1
 * sample_id: codenet_5c8e7bb09d6896c7_variant_b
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
void accumulate_neighbor_digit_lengths(const int *src, int rows, int cols, int src_stride, int *dst, int dst_stride) {
    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int sum = 0;
            int rr = r - 1;
            while (rr <= r + 1) {
                if (rr >= 0 && rr < rows) {
                    int cc = c - 1;
                    while (cc <= c + 1) {
                        if (cc >= 0 && cc < cols) {
                            int v = src[rr * src_stride + cc];
                            unsigned int u = (v < 0) ? (unsigned int)(-(long long)v) : (unsigned int)v;

                            int digits = 1;
                            while (u >= 10U) {
                                u /= 10U;
                                digits++;
                            }
                            sum += digits;
                        }
                        cc++;
                    }
                }
                rr++;
            }
            dst[r * dst_stride + c] = sum;
            c++;
        }
        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void accumulate_neighbor_digit_lengths(const int *src, int rows, int cols, int src_stride, int *dst, int dst_stride)
{
    for (int r = 0; r < rows; ++r) {
        int *dst_row = dst + r * dst_stride;

        if (r <= 0 || r >= rows - 1 || cols < 3) {
            for (int c = 0; c < cols; ++c) {
                int sum = 0;
                for (int rr = r - 1; rr <= r + 1; ++rr) {
                    if (rr < 0 || rr >= rows) continue;
                    for (int cc = c - 1; cc <= c + 1; ++cc) {
                        if (cc < 0 || cc >= cols) continue;
                        int v = src[rr * src_stride + cc];
                        unsigned int u = (v < 0) ? (unsigned int)(-(long long)v) : (unsigned int)v;
                        int digits = 1;
                        digits += (u > 9U);
                        digits += (u > 99U);
                        digits += (u > 999U);
                        digits += (u > 9999U);
                        digits += (u > 99999U);
                        digits += (u > 999999U);
                        digits += (u > 9999999U);
                        digits += (u > 99999999U);
                        digits += (u > 999999999U);
                        sum += digits;
                    }
                }
                dst_row[c] = sum;
            }
            continue;
        }

        {
            int sum = 0;
            for (int rr = r - 1; rr <= r + 1; ++rr) {
                for (int cc = 0; cc <= 1; ++cc) {
                    int v = src[rr * src_stride + cc];
                    unsigned int u = (v < 0) ? (unsigned int)(-(long long)v) : (unsigned int)v;
                    int digits = 1;
                    digits += (u > 9U);
                    digits += (u > 99U);
                    digits += (u > 999U);
                    digits += (u > 9999U);
                    digits += (u > 99999U);
                    digits += (u > 999999U);
                    digits += (u > 9999999U);
                    digits += (u > 99999999U);
                    digits += (u > 999999999U);
                    sum += digits;
                }
            }
            dst_row[0] = sum;
        }

        int c = 1;
        const int interior_end = cols - 1;
        while (c < interior_end) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c));
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t zero = __riscv_vmv_v_x_i32m1(0, vl);

            for (int dr = -1; dr <= 1; ++dr) {
                const int *base = src + (r + dr) * src_stride + (c - 1);

                vint32m1_t v0 = __riscv_vle32_v_i32m1((const int32_t *)(base + 0), vl);
                vbool32_t neg0 = __riscv_vmslt_vx_i32m1_b32(v0, 0, vl);
                vint32m1_t v0neg = __riscv_vneg_v_i32m1(v0, vl);
                vint32m1_t ax0 = __riscv_vmerge_vvm_i32m1(v0, v0neg, neg0, vl);
                vint32m1_t d0 = __riscv_vmv_v_x_i32m1(1, vl);
                vbool32_t m0;
                m0 = __riscv_vmsgt_vx_i32m1_b32(ax0, 9, vl);
                d0 = __riscv_vadd_vv_i32m1(d0, __riscv_vmerge_vxm_i32m1(zero, 1, m0, vl), vl);
                m0 = __riscv_vmsgt_vx_i32m1_b32(ax0, 99, vl);
                d0 = __riscv_vadd_vv_i32m1(d0, __riscv_vmerge_vxm_i32m1(zero, 1, m0, vl), vl);
                m0 = __riscv_vmsgt_vx_i32m1_b32(ax0, 999, vl);
                d0 = __riscv_vadd_vv_i32m1(d0, __riscv_vmerge_vxm_i32m1(zero, 1, m0, vl), vl);
                m0 = __riscv_vmsgt_vx_i32m1_b32(ax0, 9999, vl);
                d0 = __riscv_vadd_vv_i32m1(d0, __riscv_vmerge_vxm_i32m1(zero, 1, m0, vl), vl);
                m0 = __riscv_vmsgt_vx_i32m1_b32(ax0, 99999, vl);
                d0 = __riscv_vadd_vv_i32m1(d0, __riscv_vmerge_vxm_i32m1(zero, 1, m0, vl), vl);
                m0 = __riscv_vmsgt_vx_i32m1_b32(ax0, 999999, vl);
                d0 = __riscv_vadd_vv_i32m1(d0, __riscv_vmerge_vxm_i32m1(zero, 1, m0, vl), vl);
                m0 = __riscv_vmsgt_vx_i32m1_b32(ax0, 9999999, vl);
                d0 = __riscv_vadd_vv_i32m1(d0, __riscv_vmerge_vxm_i32m1(zero, 1, m0, vl), vl);
                m0 = __riscv_vmsgt_vx_i32m1_b32(ax0, 99999999, vl);
                d0 = __riscv_vadd_vv_i32m1(d0, __riscv_vmerge_vxm_i32m1(zero, 1, m0, vl), vl);
                m0 = __riscv_vmsgt_vx_i32m1_b32(ax0, 999999999, vl);
                d0 = __riscv_vadd_vv_i32m1(d0, __riscv_vmerge_vxm_i32m1(zero, 1, m0, vl), vl);
                vbool32_t intmin0 = __riscv_vmseq_vx_i32m1_b32(ax0, (-2147483647 - 1), vl);
                d0 = __riscv_vmerge_vxm_i32m1(d0, 10, intmin0, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, d0, vl);

                vint32m1_t v1 = __riscv_vle32_v_i32m1((const int32_t *)(base + 1), vl);
                vbool32_t neg1 = __riscv_vmslt_vx_i32m1_b32(v1, 0, vl);
                vint32m1_t v1neg = __riscv_vneg_v_i32m1(v1, vl);
                vint32m1_t ax1 = __riscv_vmerge_vvm_i32m1(v1, v1neg, neg1, vl);
                vint32m1_t d1 = __riscv_vmv_v_x_i32m1(1, vl);
                vbool32_t m1;
                m1 = __riscv_vmsgt_vx_i32m1_b32(ax1, 9, vl);
                d1 = __riscv_vadd_vv_i32m1(d1, __riscv_vmerge_vxm_i32m1(zero, 1, m1, vl), vl);
                m1 = __riscv_vmsgt_vx_i32m1_b32(ax1, 99, vl);
                d1 = __riscv_vadd_vv_i32m1(d1, __riscv_vmerge_vxm_i32m1(zero, 1, m1, vl), vl);
                m1 = __riscv_vmsgt_vx_i32m1_b32(ax1, 999, vl);
                d1 = __riscv_vadd_vv_i32m1(d1, __riscv_vmerge_vxm_i32m1(zero, 1, m1, vl), vl);
                m1 = __riscv_vmsgt_vx_i32m1_b32(ax1, 9999, vl);
                d1 = __riscv_vadd_vv_i32m1(d1, __riscv_vmerge_vxm_i32m1(zero, 1, m1, vl), vl);
                m1 = __riscv_vmsgt_vx_i32m1_b32(ax1, 99999, vl);
                d1 = __riscv_vadd_vv_i32m1(d1, __riscv_vmerge_vxm_i32m1(zero, 1, m1, vl), vl);
                m1 = __riscv_vmsgt_vx_i32m1_b32(ax1, 999999, vl);
                d1 = __riscv_vadd_vv_i32m1(d1, __riscv_vmerge_vxm_i32m1(zero, 1, m1, vl), vl);
                m1 = __riscv_vmsgt_vx_i32m1_b32(ax1, 9999999, vl);
                d1 = __riscv_vadd_vv_i32m1(d1, __riscv_vmerge_vxm_i32m1(zero, 1, m1, vl), vl);
                m1 = __riscv_vmsgt_vx_i32m1_b32(ax1, 99999999, vl);
                d1 = __riscv_vadd_vv_i32m1(d1, __riscv_vmerge_vxm_i32m1(zero, 1, m1, vl), vl);
                m1 = __riscv_vmsgt_vx_i32m1_b32(ax1, 999999999, vl);
                d1 = __riscv_vadd_vv_i32m1(d1, __riscv_vmerge_vxm_i32m1(zero, 1, m1, vl), vl);
                vbool32_t intmin1 = __riscv_vmseq_vx_i32m1_b32(ax1, (-2147483647 - 1), vl);
                d1 = __riscv_vmerge_vxm_i32m1(d1, 10, intmin1, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, d1, vl);

                vint32m1_t v2 = __riscv_vle32_v_i32m1((const int32_t *)(base + 2), vl);
                vbool32_t neg2 = __riscv_vmslt_vx_i32m1_b32(v2, 0, vl);
                vint32m1_t v2neg = __riscv_vneg_v_i32m1(v2, vl);
                vint32m1_t ax2 = __riscv_vmerge_vvm_i32m1(v2, v2neg, neg2, vl);
                vint32m1_t d2 = __riscv_vmv_v_x_i32m1(1, vl);
                vbool32_t m2;
                m2 = __riscv_vmsgt_vx_i32m1_b32(ax2, 9, vl);
                d2 = __riscv_vadd_vv_i32m1(d2, __riscv_vmerge_vxm_i32m1(zero, 1, m2, vl), vl);
                m2 = __riscv_vmsgt_vx_i32m1_b32(ax2, 99, vl);
                d2 = __riscv_vadd_vv_i32m1(d2, __riscv_vmerge_vxm_i32m1(zero, 1, m2, vl), vl);
                m2 = __riscv_vmsgt_vx_i32m1_b32(ax2, 999, vl);
                d2 = __riscv_vadd_vv_i32m1(d2, __riscv_vmerge_vxm_i32m1(zero, 1, m2, vl), vl);
                m2 = __riscv_vmsgt_vx_i32m1_b32(ax2, 9999, vl);
                d2 = __riscv_vadd_vv_i32m1(d2, __riscv_vmerge_vxm_i32m1(zero, 1, m2, vl), vl);
                m2 = __riscv_vmsgt_vx_i32m1_b32(ax2, 99999, vl);
                d2 = __riscv_vadd_vv_i32m1(d2, __riscv_vmerge_vxm_i32m1(zero, 1, m2, vl), vl);
                m2 = __riscv_vmsgt_vx_i32m1_b32(ax2, 999999, vl);
                d2 = __riscv_vadd_vv_i32m1(d2, __riscv_vmerge_vxm_i32m1(zero, 1, m2, vl), vl);
                m2 = __riscv_vmsgt_vx_i32m1_b32(ax2, 9999999, vl);
                d2 = __riscv_vadd_vv_i32m1(d2, __riscv_vmerge_vxm_i32m1(zero, 1, m2, vl), vl);
                m2 = __riscv_vmsgt_vx_i32m1_b32(ax2, 99999999, vl);
                d2 = __riscv_vadd_vv_i32m1(d2, __riscv_vmerge_vxm_i32m1(zero, 1, m2, vl), vl);
                m2 = __riscv_vmsgt_vx_i32m1_b32(ax2, 999999999, vl);
                d2 = __riscv_vadd_vv_i32m1(d2, __riscv_vmerge_vxm_i32m1(zero, 1, m2, vl), vl);
                vbool32_t intmin2 = __riscv_vmseq_vx_i32m1_b32(ax2, (-2147483647 - 1), vl);
                d2 = __riscv_vmerge_vxm_i32m1(d2, 10, intmin2, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, d2, vl);
            }

            __riscv_vse32_v_i32m1((int32_t *)(dst_row + c), vacc, vl);
            c += (int)vl;
        }

        {
            int c_last = cols - 1;
            int sum = 0;
            for (int rr = r - 1; rr <= r + 1; ++rr) {
                for (int cc = c_last - 1; cc <= c_last; ++cc) {
                    int v = src[rr * src_stride + cc];
                    unsigned int u = (v < 0) ? (unsigned int)(-(long long)v) : (unsigned int)v;
                    int digits = 1;
                    digits += (u > 9U);
                    digits += (u > 99U);
                    digits += (u > 999U);
                    digits += (u > 9999U);
                    digits += (u > 99999U);
                    digits += (u > 999999U);
                    digits += (u > 9999999U);
                    digits += (u > 99999999U);
                    digits += (u > 999999999U);
                    sum += digits;
                }
            }
            dst_row[c_last] = sum;
        }
    }
}
