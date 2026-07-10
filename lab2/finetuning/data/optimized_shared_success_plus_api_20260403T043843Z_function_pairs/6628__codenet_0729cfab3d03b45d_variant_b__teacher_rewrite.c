/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6628
 * Dataset record id: teacher::codenet_0729cfab3d03b45d_variant_b::grounded_direct_v1
 * sample_id: codenet_0729cfab3d03b45d_variant_b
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
int digit_adaptive_neighborhood_filter(const int *src, int rows, int cols, int src_stride, int *dst, int dst_stride) {
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || src_stride < cols || dst_stride < cols) {
        return -1;
    }

    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int center = src[r * src_stride + c];
            unsigned int ucenter = (unsigned int)center;
            if (center < 0) {
                ucenter = 0u - ucenter;
            }

            int center_digits = 1;
            while (ucenter >= 10u) {
                ucenter /= 10u;
                center_digits++;
            }

            int sum = 0;
            int count = 0;

            int rr = r - 1;
            while (rr <= r + 1) {
                int cc = c - 1;
                while (cc <= c + 1) {
                    if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                        int v = src[rr * src_stride + cc];
                        unsigned int uv = (unsigned int)v;
                        if (v < 0) {
                            uv = 0u - uv;
                        }

                        int digits = 1;
                        while (uv >= 10u) {
                            uv /= 10u;
                            digits++;
                        }

                        if (digits == center_digits) {
                            sum += v;
                            count++;
                        }
                    }
                    cc++;
                }
                rr++;
            }

            if (count > 0) {
                dst[r * dst_stride + c] = sum / count;
            } else {
                dst[r * dst_stride + c] = center;
            }

            c++;
        }
        r++;
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int digit_adaptive_neighborhood_filter(const int *src, int rows, int cols, int src_stride, int *dst, int dst_stride)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || src_stride < cols || dst_stride < cols) {
        return -1;
    }

    if (rows < 3 || cols < 3) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                int center = src[r * src_stride + c];
                unsigned int ucenter = (unsigned int)center;
                if (center < 0) {
                    ucenter = 0u - ucenter;
                }

                int center_digits;
                if (ucenter >= 1000000000u)
                    center_digits = 10;
                else if (ucenter >= 100000000u)
                    center_digits = 9;
                else if (ucenter >= 10000000u)
                    center_digits = 8;
                else if (ucenter >= 1000000u)
                    center_digits = 7;
                else if (ucenter >= 100000u)
                    center_digits = 6;
                else if (ucenter >= 10000u)
                    center_digits = 5;
                else if (ucenter >= 1000u)
                    center_digits = 4;
                else if (ucenter >= 100u)
                    center_digits = 3;
                else if (ucenter >= 10u)
                    center_digits = 2;
                else
                    center_digits = 1;

                int sum = 0;
                int count = 0;
                for (int rr = r - 1; rr <= r + 1; ++rr) {
                    for (int cc = c - 1; cc <= c + 1; ++cc) {
                        if ((unsigned)rr < (unsigned)rows && (unsigned)cc < (unsigned)cols) {
                            int v = src[rr * src_stride + cc];
                            unsigned int uv = (unsigned int)v;
                            if (v < 0) {
                                uv = 0u - uv;
                            }

                            int digits;
                            if (uv >= 1000000000u)
                                digits = 10;
                            else if (uv >= 100000000u)
                                digits = 9;
                            else if (uv >= 10000000u)
                                digits = 8;
                            else if (uv >= 1000000u)
                                digits = 7;
                            else if (uv >= 100000u)
                                digits = 6;
                            else if (uv >= 10000u)
                                digits = 5;
                            else if (uv >= 1000u)
                                digits = 4;
                            else if (uv >= 100u)
                                digits = 3;
                            else if (uv >= 10u)
                                digits = 2;
                            else
                                digits = 1;

                            if (digits == center_digits) {
                                sum += v;
                                count++;
                            }
                        }
                    }
                }

                dst[r * dst_stride + c] = (count > 0) ? (sum / count) : center;
            }
        }
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        int *out_row = dst + r * dst_stride;
        const int *row0 = src + r * src_stride;

        if (r == 0 || r == rows - 1) {
            for (int c = 0; c < cols; ++c) {
                int center = row0[c];
                unsigned int ucenter = (unsigned int)center;
                if (center < 0) {
                    ucenter = 0u - ucenter;
                }

                int center_digits;
                if (ucenter >= 1000000000u)
                    center_digits = 10;
                else if (ucenter >= 100000000u)
                    center_digits = 9;
                else if (ucenter >= 10000000u)
                    center_digits = 8;
                else if (ucenter >= 1000000u)
                    center_digits = 7;
                else if (ucenter >= 100000u)
                    center_digits = 6;
                else if (ucenter >= 10000u)
                    center_digits = 5;
                else if (ucenter >= 1000u)
                    center_digits = 4;
                else if (ucenter >= 100u)
                    center_digits = 3;
                else if (ucenter >= 10u)
                    center_digits = 2;
                else
                    center_digits = 1;

                int sum = 0;
                int count = 0;
                for (int rr = r - 1; rr <= r + 1; ++rr) {
                    for (int cc = c - 1; cc <= c + 1; ++cc) {
                        if ((unsigned)rr < (unsigned)rows && (unsigned)cc < (unsigned)cols) {
                            int v = src[rr * src_stride + cc];
                            unsigned int uv = (unsigned int)v;
                            if (v < 0) {
                                uv = 0u - uv;
                            }

                            int digits;
                            if (uv >= 1000000000u)
                                digits = 10;
                            else if (uv >= 100000000u)
                                digits = 9;
                            else if (uv >= 10000000u)
                                digits = 8;
                            else if (uv >= 1000000u)
                                digits = 7;
                            else if (uv >= 100000u)
                                digits = 6;
                            else if (uv >= 10000u)
                                digits = 5;
                            else if (uv >= 1000u)
                                digits = 4;
                            else if (uv >= 100u)
                                digits = 3;
                            else if (uv >= 10u)
                                digits = 2;
                            else
                                digits = 1;

                            if (digits == center_digits) {
                                sum += v;
                                count++;
                            }
                        }
                    }
                }

                out_row[c] = (count > 0) ? (sum / count) : center;
            }
            continue;
        }

        const int *rowm1 = src + (r - 1) * src_stride;
        const int *rowp1 = src + (r + 1) * src_stride;

        for (int c = 0; c < cols; c += (cols - 1)) {
            int center = row0[c];
            unsigned int ucenter = (unsigned int)center;
            if (center < 0) {
                ucenter = 0u - ucenter;
            }

            int center_digits;
            if (ucenter >= 1000000000u)
                center_digits = 10;
            else if (ucenter >= 100000000u)
                center_digits = 9;
            else if (ucenter >= 10000000u)
                center_digits = 8;
            else if (ucenter >= 1000000u)
                center_digits = 7;
            else if (ucenter >= 100000u)
                center_digits = 6;
            else if (ucenter >= 10000u)
                center_digits = 5;
            else if (ucenter >= 1000u)
                center_digits = 4;
            else if (ucenter >= 100u)
                center_digits = 3;
            else if (ucenter >= 10u)
                center_digits = 2;
            else
                center_digits = 1;

            int sum = 0;
            int count = 0;
            for (int rr = r - 1; rr <= r + 1; ++rr) {
                for (int cc = c - 1; cc <= c + 1; ++cc) {
                    if ((unsigned)cc < (unsigned)cols) {
                        int v = src[rr * src_stride + cc];
                        unsigned int uv = (unsigned int)v;
                        if (v < 0) {
                            uv = 0u - uv;
                        }

                        int digits;
                        if (uv >= 1000000000u)
                            digits = 10;
                        else if (uv >= 100000000u)
                            digits = 9;
                        else if (uv >= 10000000u)
                            digits = 8;
                        else if (uv >= 1000000u)
                            digits = 7;
                        else if (uv >= 100000u)
                            digits = 6;
                        else if (uv >= 10000u)
                            digits = 5;
                        else if (uv >= 1000u)
                            digits = 4;
                        else if (uv >= 100u)
                            digits = 3;
                        else if (uv >= 10u)
                            digits = 2;
                        else
                            digits = 1;

                        if (digits == center_digits) {
                            sum += v;
                            count++;
                        }
                    }
                }
            }

            out_row[c] = (count > 0) ? (sum / count) : center;
        }

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

            const int32_t *p00 = (const int32_t *)(rowm1 + (c - 1));
            const int32_t *p01 = (const int32_t *)(rowm1 + c);
            const int32_t *p02 = (const int32_t *)(rowm1 + (c + 1));
            const int32_t *p10 = (const int32_t *)(row0 + (c - 1));
            const int32_t *p11 = (const int32_t *)(row0 + c);
            const int32_t *p12 = (const int32_t *)(row0 + (c + 1));
            const int32_t *p20 = (const int32_t *)(rowp1 + (c - 1));
            const int32_t *p21 = (const int32_t *)(rowp1 + c);
            const int32_t *p22 = (const int32_t *)(rowp1 + (c + 1));

            vint32m1_t v11 = __riscv_vle32_v_i32m1(p11, vl);

            vint32m1_t vsign = __riscv_vsra_vx_i32m1(v11, 31, vl);
            vint32m1_t vabs_i = __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(v11, vsign, vl), vsign, vl);
            vuint32m1_t vuabs = __riscv_vreinterpret_v_i32m1_u32m1(vabs_i);

            vint32m1_t vcenter_digits = __riscv_vmv_v_x_i32m1(1, vl);
            vbool32_t m;
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 10u, vl);
            vcenter_digits = __riscv_vadd_vx_i32m1_m(m, vcenter_digits, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 100u, vl);
            vcenter_digits = __riscv_vadd_vx_i32m1_m(m, vcenter_digits, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 1000u, vl);
            vcenter_digits = __riscv_vadd_vx_i32m1_m(m, vcenter_digits, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 10000u, vl);
            vcenter_digits = __riscv_vadd_vx_i32m1_m(m, vcenter_digits, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 100000u, vl);
            vcenter_digits = __riscv_vadd_vx_i32m1_m(m, vcenter_digits, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 1000000u, vl);
            vcenter_digits = __riscv_vadd_vx_i32m1_m(m, vcenter_digits, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 10000000u, vl);
            vcenter_digits = __riscv_vadd_vx_i32m1_m(m, vcenter_digits, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 100000000u, vl);
            vcenter_digits = __riscv_vadd_vx_i32m1_m(m, vcenter_digits, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 1000000000u, vl);
            vcenter_digits = __riscv_vadd_vx_i32m1_m(m, vcenter_digits, 1, vl);

            vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vcount = __riscv_vmv_v_x_i32m1(0, vl);

            vint32m1_t vn;
            vint32m1_t vnd;
            vbool32_t meq;

            vn = __riscv_vle32_v_i32m1(p00, vl);
            vsign = __riscv_vsra_vx_i32m1(vn, 31, vl);
            vabs_i = __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(vn, vsign, vl), vsign, vl);
            vuabs = __riscv_vreinterpret_v_i32m1_u32m1(vabs_i);
            vnd = __riscv_vmv_v_x_i32m1(1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 10u, vl);
            vnd = __riscv_vadd_vx_i32m1_m(m, vnd, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 100u, vl);
            vnd = __riscv_vadd_vx_i32m1_m(m, vnd, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 1000u, vl);
            vnd = __riscv_vadd_vx_i32m1_m(m, vnd, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 10000u, vl);
            vnd = __riscv_vadd_vx_i32m1_m(m, vnd, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 100000u, vl);
            vnd = __riscv_vadd_vx_i32m1_m(m, vnd, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 1000000u, vl);
            vnd = __riscv_vadd_vx_i32m1_m(m, vnd, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 10000000u, vl);
            vnd = __riscv_vadd_vx_i32m1_m(m, vnd, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 100000000u, vl);
            vnd = __riscv_vadd_vx_i32m1_m(m, vnd, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 1000000000u, vl);
            vnd = __riscv_vadd_vx_i32m1_m(m, vnd, 1, vl);
            meq = __riscv_vmseq_vv_i32m1_b32(vnd, vcenter_digits, vl);
            vsum = __riscv_vadd_vv_i32m1_m(meq, vsum, vn, vl);
            vcount = __riscv_vadd_vx_i32m1_m(meq, vcount, 1, vl);

            vn = __riscv_vle32_v_i32m1(p01, vl);
            vsign = __riscv_vsra_vx_i32m1(vn, 31, vl);
            vabs_i = __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(vn, vsign, vl), vsign, vl);
            vuabs = __riscv_vreinterpret_v_i32m1_u32m1(vabs_i);
            vnd = __riscv_vmv_v_x_i32m1(1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 10u, vl);
            vnd = __riscv_vadd_vx_i32m1_m(m, vnd, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 100u, vl);
            vnd = __riscv_vadd_vx_i32m1_m(m, vnd, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 1000u, vl);
            vnd = __riscv_vadd_vx_i32m1_m(m, vnd, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 10000u, vl);
            vnd = __riscv_vadd_vx_i32m1_m(m, vnd, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 100000u, vl);
            vnd = __riscv_vadd_vx_i32m1_m(m, vnd, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 1000000u, vl);
            vnd = __riscv_vadd_vx_i32m1_m(m, vnd, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 10000000u, vl);
            vnd = __riscv_vadd_vx_i32m1_m(m, vnd, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 100000000u, vl);
            vnd = __riscv_vadd_vx_i32m1_m(m, vnd, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 1000000000u, vl);
            vnd = __riscv_vadd_vx_i32m1_m(m, vnd, 1, vl);
            meq = __riscv_vmseq_vv_i32m1_b32(vnd, vcenter_digits, vl);
            vsum = __riscv_vadd_vv_i32m1_m(meq, vsum, vn, vl);
            vcount = __riscv_vadd_vx_i32m1_m(meq, vcount, 1, vl);

            vn = __riscv_vle32_v_i32m1(p02, vl);
            vsign = __riscv_vsra_vx_i32m1(vn, 31, vl);
            vabs_i = __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(vn, vsign, vl), vsign, vl);
            vuabs = __riscv_vreinterpret_v_i32m1_u32m1(vabs_i);
            vnd = __riscv_vmv_v_x_i32m1(1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 10u, vl);
            vnd = __riscv_vadd_vx_i32m1_m(m, vnd, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 100u, vl);
            vnd = __riscv_vadd_vx_i32m1_m(m, vnd, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 1000u, vl);
            vnd = __riscv_vadd_vx_i32m1_m(m, vnd, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 10000u, vl);
            vnd = __riscv_vadd_vx_i32m1_m(m, vnd, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 100000u, vl);
            vnd = __riscv_vadd_vx_i32m1_m(m, vnd, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 1000000u, vl);
            vnd = __riscv_vadd_vx_i32m1_m(m, vnd, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 10000000u, vl);
            vnd = __riscv_vadd_vx_i32m1_m(m, vnd, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 100000000u, vl);
            vnd = __riscv_vadd_vx_i32m1_m(m, vnd, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 1000000000u, vl);
            vnd = __riscv_vadd_vx_i32m1_m(m, vnd, 1, vl);
            meq = __riscv_vmseq_vv_i32m1_b32(vnd, vcenter_digits, vl);
            vsum = __riscv_vadd_vv_i32m1_m(meq, vsum, vn, vl);
            vcount = __riscv_vadd_vx_i32m1_m(meq, vcount, 1, vl);

            vn = __riscv_vle32_v_i32m1(p10, vl);
            vsign = __riscv_vsra_vx_i32m1(vn, 31, vl);
            vabs_i = __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(vn, vsign, vl), vsign, vl);
            vuabs = __riscv_vreinterpret_v_i32m1_u32m1(vabs_i);
            vnd = __riscv_vmv_v_x_i32m1(1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 10u, vl);
            vnd = __riscv_vadd_vx_i32m1_m(m, vnd, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 100u, vl);
            vnd = __riscv_vadd_vx_i32m1_m(m, vnd, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 1000u, vl);
            vnd = __riscv_vadd_vx_i32m1_m(m, vnd, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 10000u, vl);
            vnd = __riscv_vadd_vx_i32m1_m(m, vnd, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 100000u, vl);
            vnd = __riscv_vadd_vx_i32m1_m(m, vnd, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 1000000u, vl);
            vnd = __riscv_vadd_vx_i32m1_m(m, vnd, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 10000000u, vl);
            vnd = __riscv_vadd_vx_i32m1_m(m, vnd, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 100000000u, vl);
            vnd = __riscv_vadd_vx_i32m1_m(m, vnd, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 1000000000u, vl);
            vnd = __riscv_vadd_vx_i32m1_m(m, vnd, 1, vl);
            meq = __riscv_vmseq_vv_i32m1_b32(vnd, vcenter_digits, vl);
            vsum = __riscv_vadd_vv_i32m1_m(meq, vsum, vn, vl);
            vcount = __riscv_vadd_vx_i32m1_m(meq, vcount, 1, vl);

            vn = v11;
            vsign = __riscv_vsra_vx_i32m1(vn, 31, vl);
            vabs_i = __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(vn, vsign, vl), vsign, vl);
            vuabs = __riscv_vreinterpret_v_i32m1_u32m1(vabs_i);
            vnd = __riscv_vmv_v_x_i32m1(1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 10u, vl);
            vnd = __riscv_vadd_vx_i32m1_m(m, vnd, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 100u, vl);
            vnd = __riscv_vadd_vx_i32m1_m(m, vnd, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 1000u, vl);
            vnd = __riscv_vadd_vx_i32m1_m(m, vnd, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 10000u, vl);
            vnd = __riscv_vadd_vx_i32m1_m(m, vnd, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 100000u, vl);
            vnd = __riscv_vadd_vx_i32m1_m(m, vnd, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 1000000u, vl);
            vnd = __riscv_vadd_vx_i32m1_m(m, vnd, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 10000000u, vl);
            vnd = __riscv_vadd_vx_i32m1_m(m, vnd, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 100000000u, vl);
            vnd = __riscv_vadd_vx_i32m1_m(m, vnd, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 1000000000u, vl);
            vnd = __riscv_vadd_vx_i32m1_m(m, vnd, 1, vl);
            meq = __riscv_vmseq_vv_i32m1_b32(vnd, vcenter_digits, vl);
            vsum = __riscv_vadd_vv_i32m1_m(meq, vsum, vn, vl);
            vcount = __riscv_vadd_vx_i32m1_m(meq, vcount, 1, vl);

            vn = __riscv_vle32_v_i32m1(p12, vl);
            vsign = __riscv_vsra_vx_i32m1(vn, 31, vl);
            vabs_i = __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(vn, vsign, vl), vsign, vl);
            vuabs = __riscv_vreinterpret_v_i32m1_u32m1(vabs_i);
            vnd = __riscv_vmv_v_x_i32m1(1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 10u, vl);
            vnd = __riscv_vadd_vx_i32m1_m(m, vnd, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 100u, vl);
            vnd = __riscv_vadd_vx_i32m1_m(m, vnd, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 1000u, vl);
            vnd = __riscv_vadd_vx_i32m1_m(m, vnd, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 10000u, vl);
            vnd = __riscv_vadd_vx_i32m1_m(m, vnd, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 100000u, vl);
            vnd = __riscv_vadd_vx_i32m1_m(m, vnd, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 1000000u, vl);
            vnd = __riscv_vadd_vx_i32m1_m(m, vnd, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 10000000u, vl);
            vnd = __riscv_vadd_vx_i32m1_m(m, vnd, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 100000000u, vl);
            vnd = __riscv_vadd_vx_i32m1_m(m, vnd, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 1000000000u, vl);
            vnd = __riscv_vadd_vx_i32m1_m(m, vnd, 1, vl);
            meq = __riscv_vmseq_vv_i32m1_b32(vnd, vcenter_digits, vl);
            vsum = __riscv_vadd_vv_i32m1_m(meq, vsum, vn, vl);
            vcount = __riscv_vadd_vx_i32m1_m(meq, vcount, 1, vl);

            vn = __riscv_vle32_v_i32m1(p20, vl);
            vsign = __riscv_vsra_vx_i32m1(vn, 31, vl);
            vabs_i = __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(vn, vsign, vl), vsign, vl);
            vuabs = __riscv_vreinterpret_v_i32m1_u32m1(vabs_i);
            vnd = __riscv_vmv_v_x_i32m1(1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 10u, vl);
            vnd = __riscv_vadd_vx_i32m1_m(m, vnd, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 100u, vl);
            vnd = __riscv_vadd_vx_i32m1_m(m, vnd, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 1000u, vl);
            vnd = __riscv_vadd_vx_i32m1_m(m, vnd, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 10000u, vl);
            vnd = __riscv_vadd_vx_i32m1_m(m, vnd, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 100000u, vl);
            vnd = __riscv_vadd_vx_i32m1_m(m, vnd, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 1000000u, vl);
            vnd = __riscv_vadd_vx_i32m1_m(m, vnd, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 10000000u, vl);
            vnd = __riscv_vadd_vx_i32m1_m(m, vnd, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 100000000u, vl);
            vnd = __riscv_vadd_vx_i32m1_m(m, vnd, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 1000000000u, vl);
            vnd = __riscv_vadd_vx_i32m1_m(m, vnd, 1, vl);
            meq = __riscv_vmseq_vv_i32m1_b32(vnd, vcenter_digits, vl);
            vsum = __riscv_vadd_vv_i32m1_m(meq, vsum, vn, vl);
            vcount = __riscv_vadd_vx_i32m1_m(meq, vcount, 1, vl);

            vn = __riscv_vle32_v_i32m1(p21, vl);
            vsign = __riscv_vsra_vx_i32m1(vn, 31, vl);
            vabs_i = __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(vn, vsign, vl), vsign, vl);
            vuabs = __riscv_vreinterpret_v_i32m1_u32m1(vabs_i);
            vnd = __riscv_vmv_v_x_i32m1(1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 10u, vl);
            vnd = __riscv_vadd_vx_i32m1_m(m, vnd, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 100u, vl);
            vnd = __riscv_vadd_vx_i32m1_m(m, vnd, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 1000u, vl);
            vnd = __riscv_vadd_vx_i32m1_m(m, vnd, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 10000u, vl);
            vnd = __riscv_vadd_vx_i32m1_m(m, vnd, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 100000u, vl);
            vnd = __riscv_vadd_vx_i32m1_m(m, vnd, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 1000000u, vl);
            vnd = __riscv_vadd_vx_i32m1_m(m, vnd, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 10000000u, vl);
            vnd = __riscv_vadd_vx_i32m1_m(m, vnd, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 100000000u, vl);
            vnd = __riscv_vadd_vx_i32m1_m(m, vnd, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 1000000000u, vl);
            vnd = __riscv_vadd_vx_i32m1_m(m, vnd, 1, vl);
            meq = __riscv_vmseq_vv_i32m1_b32(vnd, vcenter_digits, vl);
            vsum = __riscv_vadd_vv_i32m1_m(meq, vsum, vn, vl);
            vcount = __riscv_vadd_vx_i32m1_m(meq, vcount, 1, vl);

            vn = __riscv_vle32_v_i32m1(p22, vl);
            vsign = __riscv_vsra_vx_i32m1(vn, 31, vl);
            vabs_i = __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(vn, vsign, vl), vsign, vl);
            vuabs = __riscv_vreinterpret_v_i32m1_u32m1(vabs_i);
            vnd = __riscv_vmv_v_x_i32m1(1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 10u, vl);
            vnd = __riscv_vadd_vx_i32m1_m(m, vnd, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 100u, vl);
            vnd = __riscv_vadd_vx_i32m1_m(m, vnd, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 1000u, vl);
            vnd = __riscv_vadd_vx_i32m1_m(m, vnd, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 10000u, vl);
            vnd = __riscv_vadd_vx_i32m1_m(m, vnd, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 100000u, vl);
            vnd = __riscv_vadd_vx_i32m1_m(m, vnd, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 1000000u, vl);
            vnd = __riscv_vadd_vx_i32m1_m(m, vnd, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 10000000u, vl);
            vnd = __riscv_vadd_vx_i32m1_m(m, vnd, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 100000000u, vl);
            vnd = __riscv_vadd_vx_i32m1_m(m, vnd, 1, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(vuabs, 1000000000u, vl);
            vnd = __riscv_vadd_vx_i32m1_m(m, vnd, 1, vl);
            meq = __riscv_vmseq_vv_i32m1_b32(vnd, vcenter_digits, vl);
            vsum = __riscv_vadd_vv_i32m1_m(meq, vsum, vn, vl);
            vcount = __riscv_vadd_vx_i32m1_m(meq, vcount, 1, vl);

            vbool32_t mnonzero = __riscv_vmsne_vx_i32m1_b32(vcount, 0, vl);
            vint32m1_t vcount_safe = __riscv_vmax_vx_i32m1(vcount, 1, vl);
            vint32m1_t vdiv = __riscv_vdiv_vv_i32m1(vsum, vcount_safe, vl);
            vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vdiv, v11, mnonzero, vl);

            __riscv_vse32_v_i32m1((int32_t *)(out_row + c), vout, vl);
            c += (int)vl;
        }
    }

    return 0;
}
