/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6453
 * Dataset record id: teacher::codenet_1395f239614cd51a_variant_b::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_1395f239614cd51a_variant_b
 * split: train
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
int block_gcd_normalize_2d(const int *src, int rows, int cols, int stride, int *dst) {
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols) {
        return -1;
    }

    int br = 0;
    while (br < rows) {
        int bc = 0;
        while (bc < cols) {
            int r_end = br + 2;
            int c_end = bc + 2;
            if (r_end > rows) r_end = rows;
            if (c_end > cols) c_end = cols;

            long long block_sum = 0;
            int r = br;
            while (r < r_end) {
                int c = bc;
                while (c < c_end) {
                    block_sum += src[r * stride + c];
                    c++;
                }
                r++;
            }

            int center_r = br + (r_end - br - 1) / 2;
            int center_c = bc + (c_end - bc - 1) / 2;

            long long x = src[center_r * stride + center_c];
            if (x < 0) x = -x;
            long long y = block_sum;
            if (y < 0) y = -y;

            while (y > 0) {
                long long rem = x % y;
                x = y;
                y = rem;
            }

            int offset = 0;
            if (block_sum > 0) offset = 1;
            if (block_sum < 0) offset = -1;

            r = br;
            while (r < r_end) {
                int c = bc;
                while (c < c_end) {
                    long long v = src[r * stride + c];
                    if (x != 0) {
                        v /= x;
                    }
                    dst[r * stride + c] = (int)(v + offset);
                    c++;
                }
                r++;
            }

            bc += 2;
        }
        br += 2;
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int block_gcd_normalize_2d(const int *src, int rows, int cols, int stride, int *dst)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols) {
        return -1;
    }

    if (src == dst) {
        for (int br = 0; br < rows; br += 2) {
            for (int bc = 0; bc < cols; bc += 2) {
                int r_end = br + 2;
                int c_end = bc + 2;
                if (r_end > rows) r_end = rows;
                if (c_end > cols) c_end = cols;

                long long block_sum = 0;
                for (int r = br; r < r_end; ++r) {
                    for (int c = bc; c < c_end; ++c) {
                        block_sum += (long long)src[(ptrdiff_t)r * (ptrdiff_t)stride + c];
                    }
                }

                int center_r = br + (r_end - br - 1) / 2;
                int center_c = bc + (c_end - bc - 1) / 2;

                long long x = (long long)src[(ptrdiff_t)center_r * (ptrdiff_t)stride + center_c];
                if (x < 0) x = -x;
                long long y = block_sum;
                if (y < 0) y = -y;

                while (y > 0) {
                    long long rem = x % y;
                    x = y;
                    y = rem;
                }

                int offset = 0;
                if (block_sum > 0) offset = 1;
                if (block_sum < 0) offset = -1;

                for (int r = br; r < r_end; ++r) {
                    for (int c = bc; c < c_end; ++c) {
                        long long v = (long long)src[(ptrdiff_t)r * (ptrdiff_t)stride + c];
                        if (x != 0) {
                            v /= x;
                        }
                        dst[(ptrdiff_t)r * (ptrdiff_t)stride + c] = (int)(v + (long long)offset);
                    }
                }
            }
        }
        return 0;
    }

    const int pairs = cols >> 1;
    const int rem = cols & 1;

    for (int br = 0; br < rows; br += 2) {
        const int r0 = br;
        const int r1 = br + 1;
        const int have_r1 = (r1 < rows);

        const int32_t *src0 = (const int32_t *)(src + (ptrdiff_t)r0 * (ptrdiff_t)stride);
        const int32_t *src1 = have_r1 ? (const int32_t *)(src + (ptrdiff_t)r1 * (ptrdiff_t)stride) : 0;
        int32_t *dst0 = (int32_t *)(dst + (ptrdiff_t)r0 * (ptrdiff_t)stride);
        int32_t *dst1 = have_r1 ? (int32_t *)(dst + (ptrdiff_t)r1 * (ptrdiff_t)stride) : 0;

        int cpair = 0;
        while (cpair < pairs) {
            size_t vl = __riscv_vsetvl_e64m2((size_t)(pairs - cpair));
            int bc = cpair << 1;

            vint32m1x2_t seg0 = __riscv_vlseg2e32_v_i32m1x2(src0 + bc, vl);
            vint32m1_t v00 = seg0.__val[0];
            vint32m1_t v01 = seg0.__val[1];

            vint64m2_t block_sum = __riscv_vwadd_vv_i64m2(v00, v01, vl);
            if (have_r1) {
                vint32m1x2_t seg1 = __riscv_vlseg2e32_v_i32m1x2(src1 + bc, vl);
                vint64m2_t sum1 = __riscv_vwadd_vv_i64m2(seg1.__val[0], seg1.__val[1], vl);
                block_sum = __riscv_vadd_vv_i64m2(block_sum, sum1, vl);
            }

            vint32m1_t sgn32 = __riscv_vsra_vx_i32m1(v00, 31, vl);
            vint32m1_t ax32 = __riscv_vxor_vv_i32m1(v00, sgn32, vl);
            vint32m1_t abs_center32 = __riscv_vsub_vv_i32m1(ax32, sgn32, vl);
            vint64m2_t g = __riscv_vwadd_vx_i64m2(abs_center32, 0, vl);

            vbool32_t mneg64 = __riscv_vmslt_vx_i64m2_b32(block_sum, 0, vl);
            vint64m2_t abs_sum = __riscv_vmerge_vvm_i64m2(block_sum, __riscv_vneg_v_i64m2(block_sum, vl), mneg64, vl);

            vint64m2_t b = abs_sum;
            vbool32_t active = __riscv_vmsne_vx_i64m2_b32(b, 0, vl);
            while (__riscv_vfirst_m_b32(active, vl) >= 0) {
                vint64m2_t rvec = __riscv_vrem_vv_i64m2_m(active, g, b, vl);
                g = __riscv_vmerge_vvm_i64m2(g, b, active, vl);
                b = __riscv_vmerge_vvm_i64m2(b, rvec, active, vl);
                active = __riscv_vmsne_vx_i64m2_b32(b, 0, vl);
            }

            vbool32_t gz = __riscv_vmseq_vx_i64m2_b32(g, 0, vl);
            vint64m2_t div = __riscv_vmerge_vvm_i64m2(g, __riscv_vmv_v_x_i64m2(1, vl), gz, vl);

            vbool32_t m_pos = __riscv_vmsgt_vx_i64m2_b32(block_sum, 0, vl);
            vbool32_t m_neg = __riscv_vmslt_vx_i64m2_b32(block_sum, 0, vl);
            vint32m1_t voffset = __riscv_vmv_v_x_i32m1(0, vl);
            voffset = __riscv_vmerge_vxm_i32m1(voffset, 1, m_pos, vl);
            voffset = __riscv_vmerge_vxm_i32m1(voffset, -1, m_neg, vl);

            vint64m2_t v00_64 = __riscv_vwadd_vx_i64m2(v00, 0, vl);
            vint64m2_t v01_64 = __riscv_vwadd_vx_i64m2(v01, 0, vl);
            vint32m1_t out00 = __riscv_vnsra_wx_i32m1(__riscv_vdiv_vv_i64m2(v00_64, div, vl), 0, vl);
            vint32m1_t out01 = __riscv_vnsra_wx_i32m1(__riscv_vdiv_vv_i64m2(v01_64, div, vl), 0, vl);
            out00 = __riscv_vadd_vv_i32m1(out00, voffset, vl);
            out01 = __riscv_vadd_vv_i32m1(out01, voffset, vl);

            vint32m1x2_t outseg0;
            outseg0.__val[0] = out00;
            outseg0.__val[1] = out01;
            __riscv_vsseg2e32_v_i32m1x2(dst0 + bc, outseg0, vl);

            if (have_r1) {
                vint32m1x2_t seg1 = __riscv_vlseg2e32_v_i32m1x2(src1 + bc, vl);
                vint64m2_t v10_64 = __riscv_vwadd_vx_i64m2(seg1.__val[0], 0, vl);
                vint64m2_t v11_64 = __riscv_vwadd_vx_i64m2(seg1.__val[1], 0, vl);
                vint32m1_t out10 = __riscv_vnsra_wx_i32m1(__riscv_vdiv_vv_i64m2(v10_64, div, vl), 0, vl);
                vint32m1_t out11 = __riscv_vnsra_wx_i32m1(__riscv_vdiv_vv_i64m2(v11_64, div, vl), 0, vl);
                out10 = __riscv_vadd_vv_i32m1(out10, voffset, vl);
                out11 = __riscv_vadd_vv_i32m1(out11, voffset, vl);

                vint32m1x2_t outseg1;
                outseg1.__val[0] = out10;
                outseg1.__val[1] = out11;
                __riscv_vsseg2e32_v_i32m1x2(dst1 + bc, outseg1, vl);
            }

            cpair += (int)vl;
        }

        if (rem) {
            const int c = cols - 1;
            long long block_sum = (long long)src0[c];
            if (have_r1) {
                block_sum += (long long)src1[c];
            }

            long long x = (long long)src0[c];
            if (x < 0) x = -x;
            long long y = block_sum;
            if (y < 0) y = -y;
            while (y > 0) {
                long long rem2 = x % y;
                x = y;
                y = rem2;
            }

            int offset = 0;
            if (block_sum > 0) offset = 1;
            if (block_sum < 0) offset = -1;

            long long v0 = (long long)src0[c];
            if (x != 0) v0 /= x;
            dst0[c] = (int)(v0 + (long long)offset);
            if (have_r1) {
                long long v1 = (long long)src1[c];
                if (x != 0) v1 /= x;
                dst1[c] = (int)(v1 + (long long)offset);
            }
        }
    }

    return 0;
}
