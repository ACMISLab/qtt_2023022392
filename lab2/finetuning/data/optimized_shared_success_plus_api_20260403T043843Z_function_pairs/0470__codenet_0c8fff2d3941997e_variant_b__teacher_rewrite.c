/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0470
 * Dataset record id: teacher::codenet_0c8fff2d3941997e_variant_b::grounded_direct_v1
 * sample_id: codenet_0c8fff2d3941997e_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int neighborhood_fold_reverse(const int *src, int rows, int cols, int stride, int *dst)
{
    const int int_max = 2147483647;
    const int int_min = -2147483647 - 1;
    int i = 0;
    int clipped_or_invalid = 0;

    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || stride < cols) {
        return -1;
    }

    while (i < rows) {
        int j = 0;
        while (j < cols) {
            int r0 = (i > 0) ? (i - 1) : i;
            int r1 = (i + 1 < rows) ? (i + 1) : i;
            int c0 = (j > 0) ? (j - 1) : j;
            int c1 = (j + 1 < cols) ? (j + 1) : j;

            long long sum = 0;
            int r = r0;
            while (r <= r1) {
                int c = c0;
                while (c <= c1) {
                    sum += src[r * stride + c];
                    c++;
                }
                r++;
            }

            int x;
            if (sum > (long long)int_max) {
                x = int_max;
                clipped_or_invalid++;
            } else if (sum < (long long)int_min) {
                x = int_min;
                clipped_or_invalid++;
            } else {
                x = (int)sum;
            }

            int rev = 0;
            int t = x;
            while (t != 0) {
                int digit = t % 10;
                t /= 10;
                if (rev > int_max / 10 || (rev == int_max / 10 && digit > 7)) {
                    rev = 0;
                    clipped_or_invalid++;
                    break;
                }
                if (rev < int_min / 10 || (rev == int_min / 10 && digit < -8)) {
                    rev = 0;
                    clipped_or_invalid++;
                    break;
                }
                rev = rev * 10 + digit;
            }

            dst[i * stride + j] = rev;
            j++;
        }
        i++;
    }

    return clipped_or_invalid;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int neighborhood_fold_reverse(const int *src, int rows, int cols, int stride, int *dst)
{
    const int int_max = 2147483647;
    const int int_min = -2147483647 - 1;
    int i = 0;
    int clipped_or_invalid = 0;

    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || stride < cols) {
        return -1;
    }

    while (i < rows) {
        int r0 = (i > 0) ? (i - 1) : i;
        int r1 = (i + 1 < rows) ? (i + 1) : i;
        int j = 0;

        while (j < cols) {
            if (cols > 2 && j > 0 && j + 1 < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - j));
                vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vl);

                for (int r = r0; r <= r1; ++r) {
                    const int *base = src + r * stride + (j - 1);
                    vint32m1_t vleft = __riscv_vle32_v_i32m1(base, vl);
                    vint32m1_t vmid = __riscv_vle32_v_i32m1(base + 1, vl);
                    vint32m1_t vright = __riscv_vle32_v_i32m1(base + 2, vl);

                    vsum = __riscv_vadd_vv_i64m2(vsum, __riscv_vwadd_vx_i64m2(vleft, 0, vl), vl);
                    vsum = __riscv_vadd_vv_i64m2(vsum, __riscv_vwadd_vx_i64m2(vmid, 0, vl), vl);
                    vsum = __riscv_vadd_vv_i64m2(vsum, __riscv_vwadd_vx_i64m2(vright, 0, vl), vl);
                }

                vbool32_t m_gt = __riscv_vmsgt_vx_i64m2_b32(vsum, (long long)int_max, vl);
                vbool32_t m_lt = __riscv_vmslt_vx_i64m2_b32(vsum, (long long)int_min, vl);
                vbool32_t m_clip = __riscv_vmor_mm_b32(m_gt, m_lt, vl);
                clipped_or_invalid += (int)__riscv_vcpop_m_b32(m_clip, vl);

                vint32m1_t vx = __riscv_vnsra_wx_i32m1(vsum, 0, vl);
                vx = __riscv_vmerge_vvm_i32m1(vx, __riscv_vmv_v_x_i32m1(int_max, vl), m_gt, vl);
                vx = __riscv_vmerge_vvm_i32m1(vx, __riscv_vmv_v_x_i32m1(int_min, vl), m_lt, vl);

                vint32m1_t vt = vx;
                vint32m1_t vrev = __riscv_vmv_v_x_i32m1(0, vl);
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

                for (int iter = 0; iter < 10; ++iter) {
                    vbool32_t m_active = __riscv_vmsne_vx_i32m1_b32(vt, 0, vl);
                    if (__riscv_vcpop_m_b32(m_active, vl) == 0) {
                        break;
                    }

                    vint32m1_t vdig = __riscv_vrem_vx_i32m1(vt, 10, vl);
                    vt = __riscv_vdiv_vx_i32m1(vt, 10, vl);

                    vbool32_t m_rev_gt_maxd = __riscv_vmsgt_vx_i32m1_b32(vrev, 214748364, vl);
                    vbool32_t m_rev_eq_maxd = __riscv_vmseq_vx_i32m1_b32(vrev, 214748364, vl);
                    vbool32_t m_dig_gt7 = __riscv_vmsgt_vx_i32m1_b32(vdig, 7, vl);
                    vbool32_t m_pos_edge = __riscv_vmand_mm_b32(m_rev_eq_maxd, m_dig_gt7, vl);
                    vbool32_t m_over_pos = __riscv_vmor_mm_b32(m_rev_gt_maxd, m_pos_edge, vl);

                    vbool32_t m_rev_lt_mind = __riscv_vmslt_vx_i32m1_b32(vrev, -214748364, vl);
                    vbool32_t m_rev_eq_mind = __riscv_vmseq_vx_i32m1_b32(vrev, -214748364, vl);
                    vbool32_t m_dig_lt8 = __riscv_vmslt_vx_i32m1_b32(vdig, -8, vl);
                    vbool32_t m_neg_edge = __riscv_vmand_mm_b32(m_rev_eq_mind, m_dig_lt8, vl);
                    vbool32_t m_over_neg = __riscv_vmor_mm_b32(m_rev_lt_mind, m_neg_edge, vl);

                    vbool32_t m_over = __riscv_vmor_mm_b32(m_over_pos, m_over_neg, vl);
                    m_over = __riscv_vmand_mm_b32(m_over, m_active, vl);
                    clipped_or_invalid += (int)__riscv_vcpop_m_b32(m_over, vl);

                    vbool32_t m_not_over = __riscv_vmnot_m_b32(m_over, vl);
                    vbool32_t m_update = __riscv_vmand_mm_b32(m_active, m_not_over, vl);

                    vint32m1_t vnext = __riscv_vadd_vv_i32m1(__riscv_vmul_vx_i32m1(vrev, 10, vl), vdig, vl);
                    vrev = __riscv_vmerge_vvm_i32m1(vrev, vnext, m_update, vl);
                    vrev = __riscv_vmerge_vvm_i32m1(vrev, vzero, m_over, vl);
                    vt = __riscv_vmerge_vvm_i32m1(vt, vzero, m_over, vl);
                }

                __riscv_vse32_v_i32m1(dst + (long)i * stride + j, vrev, vl);
                j += (int)vl;
            } else {
                int c0 = (j > 0) ? (j - 1) : j;
                int c1 = (j + 1 < cols) ? (j + 1) : j;
                long long sum = 0;
                int r = r0;

                while (r <= r1) {
                    int c = c0;
                    while (c <= c1) {
                        sum += src[r * stride + c];
                        c++;
                    }
                    r++;
                }

                {
                    int x;
                    int rev = 0;
                    int t;

                    if (sum > (long long)int_max) {
                        x = int_max;
                        clipped_or_invalid++;
                    } else if (sum < (long long)int_min) {
                        x = int_min;
                        clipped_or_invalid++;
                    } else {
                        x = (int)sum;
                    }

                    t = x;
                    while (t != 0) {
                        int digit = t % 10;
                        t /= 10;
                        if (rev > int_max / 10 || (rev == int_max / 10 && digit > 7)) {
                            rev = 0;
                            clipped_or_invalid++;
                            break;
                        }
                        if (rev < int_min / 10 || (rev == int_min / 10 && digit < -8)) {
                            rev = 0;
                            clipped_or_invalid++;
                            break;
                        }
                        rev = rev * 10 + digit;
                    }

                    dst[i * stride + j] = rev;
                }

                j++;
            }
        }

        i++;
    }

    return clipped_or_invalid;
}
