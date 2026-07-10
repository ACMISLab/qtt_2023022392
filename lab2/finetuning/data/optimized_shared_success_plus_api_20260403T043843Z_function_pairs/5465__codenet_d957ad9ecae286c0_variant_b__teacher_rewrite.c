/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5465
 * Dataset record id: teacher::codenet_d957ad9ecae286c0_variant_b::grounded_direct_v1
 * sample_id: codenet_d957ad9ecae286c0_variant_b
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
void normalize_neighborhood_by_gcd(const int *src, int *dst, int rows, int cols, int stride) {
    int r = 0;
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols) {
        return;
    }

    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int r0 = (r > 0) ? (r - 1) : r;
            int r1 = (r + 1 < rows) ? (r + 1) : r;
            int c0 = (c > 0) ? (c - 1) : c;
            int c1 = (c + 1 < cols) ? (c + 1) : c;

            int rr = r0;
            int sum = 0;
            int g = 0;

            while (rr <= r1) {
                int cc = c0;
                while (cc <= c1) {
                    int v = src[rr * stride + cc];
                    int a = (v < 0) ? -v : v;
                    sum += v;

                    if (a != 0) {
                        if (g == 0) {
                            g = a;
                        } else {
                            int x = g;
                            int y = a;
                            while (y > 0) {
                                int rem = x % y;
                                x = y;
                                y = rem;
                            }
                            g = x;
                        }
                    }
                    cc++;
                }
                rr++;
            }

            dst[r * stride + c] = (g == 0) ? 0 : (sum / g);
            c++;
        }
        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void normalize_neighborhood_by_gcd(const int *src, int *dst, int rows, int cols, int stride)
{
    int r = 0;
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols) {
        return;
    }

    if (rows < 3 || cols < 3 || src == dst) {
        while (r < rows) {
            int c = 0;
            while (c < cols) {
                int r0 = (r > 0) ? (r - 1) : r;
                int r1 = (r + 1 < rows) ? (r + 1) : r;
                int c0 = (c > 0) ? (c - 1) : c;
                int c1 = (c + 1 < cols) ? (c + 1) : c;

                int rr = r0;
                int sum = 0;
                int g = 0;

                while (rr <= r1) {
                    int cc = c0;
                    while (cc <= c1) {
                        int v = src[rr * stride + cc];
                        int a = (v < 0) ? -v : v;
                        sum += v;

                        if (a != 0) {
                            if (g == 0) {
                                g = a;
                            } else {
                                int x = g;
                                int y = a;
                                while (y > 0) {
                                    int rem = x % y;
                                    x = y;
                                    y = rem;
                                }
                                g = x;
                            }
                        }
                        cc++;
                    }
                    rr++;
                }

                dst[r * stride + c] = (g == 0) ? 0 : (sum / g);
                c++;
            }
            r++;
        }
        return;
    }

    for (int edge = 0; edge < 2; ++edge) {
        int rr = (edge == 0) ? 0 : (rows - 1);
        for (int c = 0; c < cols; ++c) {
            int r0 = (rr > 0) ? (rr - 1) : rr;
            int r1 = (rr + 1 < rows) ? (rr + 1) : rr;
            int c0 = (c > 0) ? (c - 1) : c;
            int c1 = (c + 1 < cols) ? (c + 1) : c;
            int sum = 0;
            int g = 0;

            for (int rscan = r0; rscan <= r1; ++rscan) {
                for (int cscan = c0; cscan <= c1; ++cscan) {
                    int v = src[rscan * stride + cscan];
                    int a = (v < 0) ? -v : v;
                    sum += v;
                    if (a != 0) {
                        if (g == 0) {
                            g = a;
                        } else {
                            int x = g;
                            int y = a;
                            while (y > 0) {
                                int rem = x % y;
                                x = y;
                                y = rem;
                            }
                            g = x;
                        }
                    }
                }
            }
            dst[rr * stride + c] = (g == 0) ? 0 : (sum / g);
        }
    }

    for (r = 1; r < rows - 1; ++r) {
        for (int edge = 0; edge < 2; ++edge) {
            int c = (edge == 0) ? 0 : (cols - 1);
            int r0 = r - 1;
            int r1 = r + 1;
            int c0 = (c > 0) ? (c - 1) : c;
            int c1 = (c + 1 < cols) ? (c + 1) : c;
            int sum = 0;
            int g = 0;

            for (int rscan = r0; rscan <= r1; ++rscan) {
                for (int cscan = c0; cscan <= c1; ++cscan) {
                    int v = src[rscan * stride + cscan];
                    int a = (v < 0) ? -v : v;
                    sum += v;
                    if (a != 0) {
                        if (g == 0) {
                            g = a;
                        } else {
                            int x = g;
                            int y = a;
                            while (y > 0) {
                                int rem = x % y;
                                x = y;
                                y = rem;
                            }
                            g = x;
                        }
                    }
                }
            }
            dst[r * stride + c] = (g == 0) ? 0 : (sum / g);
        }

        const int *row0 = src + (r - 1) * stride;
        const int *row1 = src + r * stride;
        const int *row2 = src + (r + 1) * stride;

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

            vint32m1_t v00 = __riscv_vle32_v_i32m1(row0 + (c - 1), vl);
            vint32m1_t v01 = __riscv_vle32_v_i32m1(row0 + c, vl);
            vint32m1_t v02 = __riscv_vle32_v_i32m1(row0 + (c + 1), vl);
            vint32m1_t v10 = __riscv_vle32_v_i32m1(row1 + (c - 1), vl);
            vint32m1_t v11 = __riscv_vle32_v_i32m1(row1 + c, vl);
            vint32m1_t v12 = __riscv_vle32_v_i32m1(row1 + (c + 1), vl);
            vint32m1_t v20 = __riscv_vle32_v_i32m1(row2 + (c - 1), vl);
            vint32m1_t v21 = __riscv_vle32_v_i32m1(row2 + c, vl);
            vint32m1_t v22 = __riscv_vle32_v_i32m1(row2 + (c + 1), vl);

            vint32m1_t vsum = __riscv_vadd_vv_i32m1(v00, v01, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v02, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v10, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v11, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v12, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v20, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v21, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v22, vl);

            vint32m1_t vg = __riscv_vmv_v_x_i32m1(0, vl);

            {
                vint32m1_t vneg = __riscv_vneg_v_i32m1(v00, vl);
                vint32m1_t vabs = __riscv_vmax_vv_i32m1(v00, vneg, vl);
                vint32m1_t x = vg;
                vint32m1_t y = vabs;
                for (;;) {
                    vbool32_t mnz = __riscv_vmsne_vx_i32m1_b32(y, 0, vl);
                    if (__riscv_vfirst_m_b32(mnz, vl) < 0) {
                        break;
                    }
                    vint32m1_t rem = __riscv_vrem_vv_i32m1_m(mnz, x, y, vl);
                    x = __riscv_vmerge_vvm_i32m1(y, x, mnz, vl);
                    y = __riscv_vmerge_vvm_i32m1(rem, y, mnz, vl);
                }
                vg = x;
            }
            {
                vint32m1_t vneg = __riscv_vneg_v_i32m1(v01, vl);
                vint32m1_t vabs = __riscv_vmax_vv_i32m1(v01, vneg, vl);
                vint32m1_t x = vg;
                vint32m1_t y = vabs;
                for (;;) {
                    vbool32_t mnz = __riscv_vmsne_vx_i32m1_b32(y, 0, vl);
                    if (__riscv_vfirst_m_b32(mnz, vl) < 0) {
                        break;
                    }
                    vint32m1_t rem = __riscv_vrem_vv_i32m1_m(mnz, x, y, vl);
                    x = __riscv_vmerge_vvm_i32m1(y, x, mnz, vl);
                    y = __riscv_vmerge_vvm_i32m1(rem, y, mnz, vl);
                }
                vg = x;
            }
            {
                vint32m1_t vneg = __riscv_vneg_v_i32m1(v02, vl);
                vint32m1_t vabs = __riscv_vmax_vv_i32m1(v02, vneg, vl);
                vint32m1_t x = vg;
                vint32m1_t y = vabs;
                for (;;) {
                    vbool32_t mnz = __riscv_vmsne_vx_i32m1_b32(y, 0, vl);
                    if (__riscv_vfirst_m_b32(mnz, vl) < 0) {
                        break;
                    }
                    vint32m1_t rem = __riscv_vrem_vv_i32m1_m(mnz, x, y, vl);
                    x = __riscv_vmerge_vvm_i32m1(y, x, mnz, vl);
                    y = __riscv_vmerge_vvm_i32m1(rem, y, mnz, vl);
                }
                vg = x;
            }
            {
                vint32m1_t vneg = __riscv_vneg_v_i32m1(v10, vl);
                vint32m1_t vabs = __riscv_vmax_vv_i32m1(v10, vneg, vl);
                vint32m1_t x = vg;
                vint32m1_t y = vabs;
                for (;;) {
                    vbool32_t mnz = __riscv_vmsne_vx_i32m1_b32(y, 0, vl);
                    if (__riscv_vfirst_m_b32(mnz, vl) < 0) {
                        break;
                    }
                    vint32m1_t rem = __riscv_vrem_vv_i32m1_m(mnz, x, y, vl);
                    x = __riscv_vmerge_vvm_i32m1(y, x, mnz, vl);
                    y = __riscv_vmerge_vvm_i32m1(rem, y, mnz, vl);
                }
                vg = x;
            }
            {
                vint32m1_t vneg = __riscv_vneg_v_i32m1(v11, vl);
                vint32m1_t vabs = __riscv_vmax_vv_i32m1(v11, vneg, vl);
                vint32m1_t x = vg;
                vint32m1_t y = vabs;
                for (;;) {
                    vbool32_t mnz = __riscv_vmsne_vx_i32m1_b32(y, 0, vl);
                    if (__riscv_vfirst_m_b32(mnz, vl) < 0) {
                        break;
                    }
                    vint32m1_t rem = __riscv_vrem_vv_i32m1_m(mnz, x, y, vl);
                    x = __riscv_vmerge_vvm_i32m1(y, x, mnz, vl);
                    y = __riscv_vmerge_vvm_i32m1(rem, y, mnz, vl);
                }
                vg = x;
            }
            {
                vint32m1_t vneg = __riscv_vneg_v_i32m1(v12, vl);
                vint32m1_t vabs = __riscv_vmax_vv_i32m1(v12, vneg, vl);
                vint32m1_t x = vg;
                vint32m1_t y = vabs;
                for (;;) {
                    vbool32_t mnz = __riscv_vmsne_vx_i32m1_b32(y, 0, vl);
                    if (__riscv_vfirst_m_b32(mnz, vl) < 0) {
                        break;
                    }
                    vint32m1_t rem = __riscv_vrem_vv_i32m1_m(mnz, x, y, vl);
                    x = __riscv_vmerge_vvm_i32m1(y, x, mnz, vl);
                    y = __riscv_vmerge_vvm_i32m1(rem, y, mnz, vl);
                }
                vg = x;
            }
            {
                vint32m1_t vneg = __riscv_vneg_v_i32m1(v20, vl);
                vint32m1_t vabs = __riscv_vmax_vv_i32m1(v20, vneg, vl);
                vint32m1_t x = vg;
                vint32m1_t y = vabs;
                for (;;) {
                    vbool32_t mnz = __riscv_vmsne_vx_i32m1_b32(y, 0, vl);
                    if (__riscv_vfirst_m_b32(mnz, vl) < 0) {
                        break;
                    }
                    vint32m1_t rem = __riscv_vrem_vv_i32m1_m(mnz, x, y, vl);
                    x = __riscv_vmerge_vvm_i32m1(y, x, mnz, vl);
                    y = __riscv_vmerge_vvm_i32m1(rem, y, mnz, vl);
                }
                vg = x;
            }
            {
                vint32m1_t vneg = __riscv_vneg_v_i32m1(v21, vl);
                vint32m1_t vabs = __riscv_vmax_vv_i32m1(v21, vneg, vl);
                vint32m1_t x = vg;
                vint32m1_t y = vabs;
                for (;;) {
                    vbool32_t mnz = __riscv_vmsne_vx_i32m1_b32(y, 0, vl);
                    if (__riscv_vfirst_m_b32(mnz, vl) < 0) {
                        break;
                    }
                    vint32m1_t rem = __riscv_vrem_vv_i32m1_m(mnz, x, y, vl);
                    x = __riscv_vmerge_vvm_i32m1(y, x, mnz, vl);
                    y = __riscv_vmerge_vvm_i32m1(rem, y, mnz, vl);
                }
                vg = x;
            }
            {
                vint32m1_t vneg = __riscv_vneg_v_i32m1(v22, vl);
                vint32m1_t vabs = __riscv_vmax_vv_i32m1(v22, vneg, vl);
                vint32m1_t x = vg;
                vint32m1_t y = vabs;
                for (;;) {
                    vbool32_t mnz = __riscv_vmsne_vx_i32m1_b32(y, 0, vl);
                    if (__riscv_vfirst_m_b32(mnz, vl) < 0) {
                        break;
                    }
                    vint32m1_t rem = __riscv_vrem_vv_i32m1_m(mnz, x, y, vl);
                    x = __riscv_vmerge_vvm_i32m1(y, x, mnz, vl);
                    y = __riscv_vmerge_vvm_i32m1(rem, y, mnz, vl);
                }
                vg = x;
            }

            vbool32_t mg = __riscv_vmsne_vx_i32m1_b32(vg, 0, vl);
            vint32m1_t vq = __riscv_vdiv_vv_i32m1_m(mg, vsum, vg, vl);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vq, vzero, mg, vl);
            __riscv_vse32_v_i32m1(dst + r * stride + c, vout, vl);

            c += (int)vl;
        }
    }
}
