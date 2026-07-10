/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3702
 * Dataset record id: teacher::codenet_8dfb542aeba9cf0c_variant_b::grounded_direct_v1
 * sample_id: codenet_8dfb542aeba9cf0c_variant_b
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
void tile_neighbor_gcd_accumulate(const int *src, int src_stride, int rows, int cols, int *dst, int dst_stride)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || src_stride < cols || dst_stride < cols) {
        return;
    }

    int block_r = 0;
    while (block_r < rows) {
        int block_c = 0;
        int r_end = block_r + 2;
        if (r_end > rows) {
            r_end = rows;
        }

        while (block_c < cols) {
            int c_end = block_c + 2;
            if (c_end > cols) {
                c_end = cols;
            }

            int r = block_r;
            while (r < r_end) {
                int c = block_c;
                while (c < c_end) {
                    int center = src[r * src_stride + c];
                    if (center < 0) {
                        center = -center;
                    }

                    int acc = 0;
                    int dr = -1;
                    while (dr <= 1) {
                        int rr = r + dr;
                        if (rr >= 0 && rr < rows) {
                            int dc = -1;
                            while (dc <= 1) {
                                int cc = c + dc;
                                if ((dr != 0 || dc != 0) && cc >= 0 && cc < cols) {
                                    int a = center;
                                    int b = src[rr * src_stride + cc];
                                    if (b < 0) {
                                        b = -b;
                                    }

                                    if (a == 0) {
                                        acc += b;
                                    } else if (b == 0) {
                                        acc += a;
                                    } else {
                                        while (a != b) {
                                            if (a > b) {
                                                a -= b;
                                            } else {
                                                b -= a;
                                            }
                                        }
                                        acc += a;
                                    }
                                }
                                dc++;
                            }
                        }
                        dr++;
                    }

                    dst[r * dst_stride + c] = acc;
                    c++;
                }
                r++;
            }

            block_c += 2;
        }

        block_r += 2;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void tile_neighbor_gcd_accumulate(const int *src, int src_stride, int rows, int cols, int *dst, int dst_stride)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || src_stride < cols || dst_stride < cols) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        const int *src_row = src + (ptrdiff_t)r * (ptrdiff_t)src_stride;
        int *dst_row = dst + (ptrdiff_t)r * (ptrdiff_t)dst_stride;

        for (int c = 0; c < cols; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            int vl_i = (int)vl;

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

            vint32m1_t vcenter = __riscv_vle32_v_i32m1((const int32_t *)(src_row + c), vl);
            vbool32_t mcenter_neg = __riscv_vmslt_vx_i32m1_b32(vcenter, 0, vl);
            vcenter = __riscv_vmerge_vvm_i32m1(
                vcenter, __riscv_vsub_vv_i32m1(vzero, vcenter, vl), mcenter_neg, vl);

            vint32m1_t vacc = vzero;

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vbool32_t mall = __riscv_vmsltu_vx_u32m1_b32(vid, (unsigned)vl_i, vl);

            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }

                const int *rowp = src + (ptrdiff_t)rr * (ptrdiff_t)src_stride;
                const int *p = rowp + c;

                vint32m1_t vrow = __riscv_vle32_v_i32m1((const int32_t *)p, vl);
                vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vrow, 0, vl);
                vint32m1_t vrow_abs = __riscv_vmerge_vvm_i32m1(
                    vrow, __riscv_vsub_vv_i32m1(vzero, vrow, vl), mneg, vl);

                int prev = (c > 0) ? p[-1] : 0;
                if (prev < 0) prev = -prev;
                vint32m1_t vwest = __riscv_vslide1up_vx_i32m1(vrow_abs, prev, vl);
                vbool32_t m_west = mall;
                if (c == 0) {
                    vbool32_t m_lane = __riscv_vmsne_vx_u32m1_b32(vid, 0, vl);
                    m_west = __riscv_vmand_mm_b32(m_west, m_lane, vl);
                }

                int next = (c + vl_i < cols) ? p[vl_i] : 0;
                if (next < 0) next = -next;
                vint32m1_t veast = __riscv_vslide1down_vx_i32m1(vrow_abs, next, vl);
                unsigned limit_e = (unsigned)(cols - c - 1);
                vbool32_t m_east = __riscv_vmsltu_vx_u32m1_b32(vid, limit_e, vl);

                for (int dc = -1; dc <= 1; ++dc) {
                    if (dr == 0 && dc == 0) {
                        continue;
                    }

                    vint32m1_t vnb;
                    vbool32_t muse;
                    if (dc == 0) {
                        vnb = vrow_abs;
                        muse = mall;
                    } else if (dc < 0) {
                        vnb = vwest;
                        muse = m_west;
                    } else {
                        vnb = veast;
                        muse = m_east;
                    }

                    vint32m1_t a = vcenter;
                    vint32m1_t b = __riscv_vmerge_vvm_i32m1(vzero, vnb, muse, vl);
                    while (1) {
                        vbool32_t m = __riscv_vmsne_vx_i32m1_b32(b, 0, vl);
                        if (__riscv_vcpop_m_b32(m, vl) == 0) break;
                        vint32m1_t t = __riscv_vrem_vv_i32m1_m(m, a, b, vl);
                        a = __riscv_vmerge_vvm_i32m1(a, b, m, vl);
                        b = __riscv_vmerge_vvm_i32m1(b, t, m, vl);
                    }

                    vacc = __riscv_vadd_vv_i32m1(
                        vacc, __riscv_vmerge_vvm_i32m1(vzero, a, muse, vl), vl);
                }
            }

            __riscv_vse32_v_i32m1((int32_t *)(dst_row + c), vacc, vl);

            c += vl_i;
        }
    }
}
