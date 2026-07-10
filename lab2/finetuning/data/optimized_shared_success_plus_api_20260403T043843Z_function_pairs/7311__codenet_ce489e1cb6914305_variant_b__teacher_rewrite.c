/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7311
 * Dataset record id: teacher::codenet_ce489e1cb6914305_variant_b::grounded_direct_v1
 * sample_id: codenet_ce489e1cb6914305_variant_b
 * split: test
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
void neighborhood_gcd_smooth(int rows, int cols, const int src[rows][cols], int dst[rows][cols])
{
    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int sum = 0;
            int count = 0;
            int rr = r - 1;
            while (rr <= r + 1) {
                int cc = c - 1;
                while (cc <= c + 1) {
                    if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                        int v = src[rr][cc];
                        if (v < 0) {
                            v = -v;
                        }
                        sum += v;
                        count += 1;
                    }
                    cc += 1;
                }
                rr += 1;
            }

            int center = src[r][c];
            int center_abs = center < 0 ? -center : center;
            int mean = count > 0 ? (sum / count) : 0;

            int x = center_abs;
            int y = mean;
            while (x != 0 && y != 0) {
                if (x > y) {
                    x %= y;
                } else {
                    y %= x;
                }
            }

            {
                int g = (x == 0) ? y : x;
                int value = g + (mean % (g + 1));
                dst[r][c] = (center < 0) ? -value : value;
            }

            c += 1;
        }
        r += 1;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void neighborhood_gcd_smooth(int rows, int cols, const int src[rows][cols], int dst[rows][cols])
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    if (rows < 3 || cols < 3) {
        int r = 0;
        while (r < rows) {
            int c = 0;
            while (c < cols) {
                int sum = 0;
                int count = 0;
                int rr = r - 1;
                while (rr <= r + 1) {
                    int cc = c - 1;
                    while (cc <= c + 1) {
                        if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                            int v = src[rr][cc];
                            if (v < 0) {
                                v = -v;
                            }
                            sum += v;
                            count += 1;
                        }
                        cc += 1;
                    }
                    rr += 1;
                }

                int center = src[r][c];
                int center_abs = center < 0 ? -center : center;
                int mean = count > 0 ? (sum / count) : 0;

                int x = center_abs;
                int y = mean;
                while (x != 0 && y != 0) {
                    if (x > y) {
                        x %= y;
                    } else {
                        y %= x;
                    }
                }

                {
                    int g = (x == 0) ? y : x;
                    int value = g + (mean % (g + 1));
                    dst[r][c] = (center < 0) ? -value : value;
                }

                c += 1;
            }
            r += 1;
        }
        return;
    }

    {
        int c = 0;
        while (c < cols) {
            int sum = 0;
            int count = 0;
            int rr = -1;
            while (rr <= 1) {
                int cc = c - 1;
                while (cc <= c + 1) {
                    if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                        int v = src[rr][cc];
                        if (v < 0) {
                            v = -v;
                        }
                        sum += v;
                        count += 1;
                    }
                    cc += 1;
                }
                rr += 1;
            }

            int center = src[0][c];
            int center_abs = center < 0 ? -center : center;
            int mean = count > 0 ? (sum / count) : 0;

            int x = center_abs;
            int y = mean;
            while (x != 0 && y != 0) {
                if (x > y) {
                    x %= y;
                } else {
                    y %= x;
                }
            }

            {
                int g = (x == 0) ? y : x;
                int value = g + (mean % (g + 1));
                dst[0][c] = (center < 0) ? -value : value;
            }

            c += 1;
        }
    }

    int abs_buf0[cols];
    int abs_buf1[cols];
    int abs_buf2[cols];
    int *abs_prev = abs_buf0;
    int *abs_curr = abs_buf1;
    int *abs_next = abs_buf2;

    {
        int j = 0;
        while (j < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - j));

            vint32m1_t v0 = __riscv_vle32_v_i32m1(&src[0][j], vl);
            vint32m1_t v1 = __riscv_vle32_v_i32m1(&src[1][j], vl);
            vint32m1_t v2 = __riscv_vle32_v_i32m1(&src[2][j], vl);

            vbool32_t m0 = __riscv_vmslt_vx_i32m1_b32(v0, 0, vl);
            vbool32_t m1 = __riscv_vmslt_vx_i32m1_b32(v1, 0, vl);
            vbool32_t m2 = __riscv_vmslt_vx_i32m1_b32(v2, 0, vl);

            vint32m1_t a0 = __riscv_vmerge_vvm_i32m1(v0, __riscv_vneg_v_i32m1(v0, vl), m0, vl);
            vint32m1_t a1 = __riscv_vmerge_vvm_i32m1(v1, __riscv_vneg_v_i32m1(v1, vl), m1, vl);
            vint32m1_t a2 = __riscv_vmerge_vvm_i32m1(v2, __riscv_vneg_v_i32m1(v2, vl), m2, vl);

            __riscv_vse32_v_i32m1(&abs_prev[j], a0, vl);
            __riscv_vse32_v_i32m1(&abs_curr[j], a1, vl);
            __riscv_vse32_v_i32m1(&abs_next[j], a2, vl);

            j += (int)vl;
        }
    }

    int r = 1;
    while (r < rows - 1) {
        int edge = 0;
        while (edge < 2) {
            int c = (edge == 0) ? 0 : (cols - 1);

            int sum = 0;
            int count = 0;
            int rr = r - 1;
            while (rr <= r + 1) {
                int cc = c - 1;
                while (cc <= c + 1) {
                    if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                        int v = src[rr][cc];
                        if (v < 0) {
                            v = -v;
                        }
                        sum += v;
                        count += 1;
                    }
                    cc += 1;
                }
                rr += 1;
            }

            int center = src[r][c];
            int center_abs = center < 0 ? -center : center;
            int mean = count > 0 ? (sum / count) : 0;

            int x = center_abs;
            int y = mean;
            while (x != 0 && y != 0) {
                if (x > y) {
                    x %= y;
                } else {
                    y %= x;
                }
            }

            {
                int g = (x == 0) ? y : x;
                int value = g + (mean % (g + 1));
                dst[r][c] = (center < 0) ? -value : value;
            }

            edge += 1;
        }

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

            vint32m1_t v00 = __riscv_vle32_v_i32m1(&abs_prev[c - 1], vl);
            vint32m1_t v01 = __riscv_vle32_v_i32m1(&abs_prev[c], vl);
            vint32m1_t v02 = __riscv_vle32_v_i32m1(&abs_prev[c + 1], vl);
            vint32m1_t v10 = __riscv_vle32_v_i32m1(&abs_curr[c - 1], vl);
            vint32m1_t v11 = __riscv_vle32_v_i32m1(&abs_curr[c], vl);
            vint32m1_t v12 = __riscv_vle32_v_i32m1(&abs_curr[c + 1], vl);
            vint32m1_t v20 = __riscv_vle32_v_i32m1(&abs_next[c - 1], vl);
            vint32m1_t v21 = __riscv_vle32_v_i32m1(&abs_next[c], vl);
            vint32m1_t v22 = __riscv_vle32_v_i32m1(&abs_next[c + 1], vl);

            vint32m1_t vsum = __riscv_vadd_vv_i32m1(v00, v01, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v02, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v10, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v11, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v12, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v20, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v21, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v22, vl);

            vint32m1_t vmean = __riscv_vdiv_vx_i32m1(vsum, 9, vl);
            vint32m1_t vcenter = __riscv_vle32_v_i32m1(&src[r][c], vl);
            vint32m1_t vx = __riscv_vle32_v_i32m1(&abs_curr[c], vl);
            vint32m1_t vy = vmean;

            vbool32_t mx = __riscv_vmsne_vx_i32m1_b32(vx, 0, vl);
            vbool32_t my = __riscv_vmsne_vx_i32m1_b32(vy, 0, vl);
            vbool32_t active = __riscv_vmand_mm_b32(mx, my, vl);

            while (__riscv_vcpop_m_b32(active, vl) != 0) {
                vbool32_t gt = __riscv_vmsgt_vv_i32m1_b32(vx, vy, vl);
                vbool32_t xmask = __riscv_vmand_mm_b32(active, gt, vl);
                vbool32_t notgt = __riscv_vmnot_m_b32(gt, vl);
                vbool32_t ymask = __riscv_vmand_mm_b32(active, notgt, vl);

                vint32m1_t vx_rem = __riscv_vrem_vv_i32m1_m(xmask, vx, vy, vl);
                vx = __riscv_vmerge_vvm_i32m1(vx, vx_rem, xmask, vl);

                vint32m1_t vy_rem = __riscv_vrem_vv_i32m1_m(ymask, vy, vx, vl);
                vy = __riscv_vmerge_vvm_i32m1(vy, vy_rem, ymask, vl);

                mx = __riscv_vmsne_vx_i32m1_b32(vx, 0, vl);
                my = __riscv_vmsne_vx_i32m1_b32(vy, 0, vl);
                active = __riscv_vmand_mm_b32(mx, my, vl);
            }

            vbool32_t x_is_zero = __riscv_vmseq_vx_i32m1_b32(vx, 0, vl);
            vint32m1_t vg = __riscv_vmerge_vvm_i32m1(vx, vy, x_is_zero, vl);
            vint32m1_t vden = __riscv_vadd_vx_i32m1(vg, 1, vl);
            vint32m1_t vrem = __riscv_vrem_vv_i32m1(vmean, vden, vl);
            vint32m1_t vval = __riscv_vadd_vv_i32m1(vg, vrem, vl);

            vbool32_t neg_mask = __riscv_vmslt_vx_i32m1_b32(vcenter, 0, vl);
            vint32m1_t vneg = __riscv_vneg_v_i32m1(vval, vl);
            vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vval, vneg, neg_mask, vl);
            __riscv_vse32_v_i32m1(&dst[r][c], vout, vl);

            c += (int)vl;
        }

        r += 1;
        if (r < rows - 1) {
            int *tmp = abs_prev;
            abs_prev = abs_curr;
            abs_curr = abs_next;
            abs_next = tmp;

            int j = 0;
            while (j < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - j));
                vint32m1_t v = __riscv_vle32_v_i32m1(&src[r + 1][j], vl);
                vbool32_t m = __riscv_vmslt_vx_i32m1_b32(v, 0, vl);
                vint32m1_t a = __riscv_vmerge_vvm_i32m1(v, __riscv_vneg_v_i32m1(v, vl), m, vl);
                __riscv_vse32_v_i32m1(&abs_next[j], a, vl);
                j += (int)vl;
            }
        }
    }

    {
        int br = rows - 1;
        int c = 0;
        while (c < cols) {
            int sum = 0;
            int count = 0;
            int rr = br - 1;
            while (rr <= br + 1) {
                int cc = c - 1;
                while (cc <= c + 1) {
                    if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                        int v = src[rr][cc];
                        if (v < 0) {
                            v = -v;
                        }
                        sum += v;
                        count += 1;
                    }
                    cc += 1;
                }
                rr += 1;
            }

            int center = src[br][c];
            int center_abs = center < 0 ? -center : center;
            int mean = count > 0 ? (sum / count) : 0;

            int x = center_abs;
            int y = mean;
            while (x != 0 && y != 0) {
                if (x > y) {
                    x %= y;
                } else {
                    y %= x;
                }
            }

            {
                int g = (x == 0) ? y : x;
                int value = g + (mean % (g + 1));
                dst[br][c] = (center < 0) ? -value : value;
            }

            c += 1;
        }
    }
}
