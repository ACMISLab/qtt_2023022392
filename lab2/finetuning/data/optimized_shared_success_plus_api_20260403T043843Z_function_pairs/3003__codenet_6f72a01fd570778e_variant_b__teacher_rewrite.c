/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3003
 * Dataset record id: teacher::codenet_6f72a01fd570778e_variant_b::grounded_direct_v1
 * sample_id: codenet_6f72a01fd570778e_variant_b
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
int neighborhood_gcd_score(int rows, int cols, const int in[rows][cols], int out[rows][cols]) {
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    int i = 0;
    int produced = 0;
    while (i < rows) {
        int j = 0;
        while (j < cols) {
            int r0 = (i > 0) ? (i - 1) : i;
            int r1 = (i + 1 < rows) ? (i + 1) : i;
            int c0 = (j > 0) ? (j - 1) : j;
            int c1 = (j + 1 < cols) ? (j + 1) : j;

            long long neigh = 0;
            int r = r0;
            while (r <= r1) {
                int c = c0;
                while (c <= c1) {
                    if (r != i || c != j) {
                        long long v = in[r][c];
                        if (v < 0) {
                            v = -v;
                        }
                        neigh += v;
                    }
                    c++;
                }
                r++;
            }

            long long center = in[i][j];
            if (center < 0) {
                center = -center;
            }

            int a = (int)(center % 2147483646LL) + 1;
            int b = (int)(neigh % 2147483646LL) + 1;

            if (a < b) {
                int t = a;
                a = b;
                b = t;
            }

            while (b != 0) {
                int rem = a % b;
                a = b;
                b = rem;
            }

            out[i][j] = a;
            produced++;
            j++;
        }
        i++;
    }

    return produced;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int neighborhood_gcd_score(int rows, int cols, const int in[rows][cols], int out[rows][cols]) {
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    const int MOD = 2147483646;
    const int BASE = 46340;
    int produced = 0;

    for (int i = 0; i < rows; ++i) {
        int mod_cur[cols];
        int q_cur[cols];
        int r_cur[cols];

        for (int c = 0; c < cols; ++c) {
            long long v = in[i][c];
            if (v < 0) {
                v = -v;
            }
            int m = (int)(v % (long long)MOD);
            mod_cur[c] = m;
            q_cur[c] = m / BASE;
            r_cur[c] = m - q_cur[c] * BASE;
        }

        int has_prev = (i > 0);
        int has_next = (i + 1 < rows);

        int q_prev[cols];
        int r_prev[cols];
        int q_next[cols];
        int r_next[cols];

        if (has_prev) {
            for (int c = 0; c < cols; ++c) {
                long long v = in[i - 1][c];
                if (v < 0) {
                    v = -v;
                }
                int m = (int)(v % (long long)MOD);
                q_prev[c] = m / BASE;
                r_prev[c] = m - q_prev[c] * BASE;
            }
        }

        if (has_next) {
            for (int c = 0; c < cols; ++c) {
                long long v = in[i + 1][c];
                if (v < 0) {
                    v = -v;
                }
                int m = (int)(v % (long long)MOD);
                q_next[c] = m / BASE;
                r_next[c] = m - q_next[c] * BASE;
            }
        }

        if (cols >= 3) {
            int j = 1;
            while (j < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - j));
                vint32m1_t vq = __riscv_vmv_v_x_i32m1(0, vl);
                vint32m1_t vr = __riscv_vmv_v_x_i32m1(0, vl);

                if (has_prev) {
                    vq = __riscv_vadd_vv_i32m1(vq, __riscv_vle32_v_i32m1(&q_prev[j - 1], vl), vl);
                    vq = __riscv_vadd_vv_i32m1(vq, __riscv_vle32_v_i32m1(&q_prev[j], vl), vl);
                    vq = __riscv_vadd_vv_i32m1(vq, __riscv_vle32_v_i32m1(&q_prev[j + 1], vl), vl);

                    vr = __riscv_vadd_vv_i32m1(vr, __riscv_vle32_v_i32m1(&r_prev[j - 1], vl), vl);
                    vr = __riscv_vadd_vv_i32m1(vr, __riscv_vle32_v_i32m1(&r_prev[j], vl), vl);
                    vr = __riscv_vadd_vv_i32m1(vr, __riscv_vle32_v_i32m1(&r_prev[j + 1], vl), vl);
                }

                vq = __riscv_vadd_vv_i32m1(vq, __riscv_vle32_v_i32m1(&q_cur[j - 1], vl), vl);
                vq = __riscv_vadd_vv_i32m1(vq, __riscv_vle32_v_i32m1(&q_cur[j + 1], vl), vl);

                vr = __riscv_vadd_vv_i32m1(vr, __riscv_vle32_v_i32m1(&r_cur[j - 1], vl), vl);
                vr = __riscv_vadd_vv_i32m1(vr, __riscv_vle32_v_i32m1(&r_cur[j + 1], vl), vl);

                if (has_next) {
                    vq = __riscv_vadd_vv_i32m1(vq, __riscv_vle32_v_i32m1(&q_next[j - 1], vl), vl);
                    vq = __riscv_vadd_vv_i32m1(vq, __riscv_vle32_v_i32m1(&q_next[j], vl), vl);
                    vq = __riscv_vadd_vv_i32m1(vq, __riscv_vle32_v_i32m1(&q_next[j + 1], vl), vl);

                    vr = __riscv_vadd_vv_i32m1(vr, __riscv_vle32_v_i32m1(&r_next[j - 1], vl), vl);
                    vr = __riscv_vadd_vv_i32m1(vr, __riscv_vle32_v_i32m1(&r_next[j], vl), vl);
                    vr = __riscv_vadd_vv_i32m1(vr, __riscv_vle32_v_i32m1(&r_next[j + 1], vl), vl);
                }
                vint64m2_t vq64 = __riscv_vsext_vf2_i64m2(vq, vl);
                vint64m2_t vr64 = __riscv_vsext_vf2_i64m2(vr, vl);
                vint64m2_t vtotal = __riscv_vadd_vv_i64m2(__riscv_vmul_vx_i64m2(vq64, (long long)BASE, vl), vr64, vl);
                vint64m2_t vmod64 = __riscv_vrem_vx_i64m2(vtotal, (long long)MOD, vl);
                vint32m1_t vneigh = __riscv_vnsra_wx_i32m1(vmod64, 0, vl);

                vint32m1_t va = __riscv_vle32_v_i32m1(&mod_cur[j], vl);
                va = __riscv_vadd_vx_i32m1(va, 1, vl);
                vint32m1_t vb = __riscv_vadd_vx_i32m1(vneigh, 1, vl);

                vint32m1_t vmin = __riscv_vmin_vv_i32m1(va, vb, vl);
                vint32m1_t vmax = __riscv_vmax_vv_i32m1(va, vb, vl);
                va = vmax;
                vb = vmin;

                while (1) {
                    vbool32_t m_nz = __riscv_vmsne_vx_i32m1_b32(vb, 0, vl);
                    if (__riscv_vcpop_m_b32(m_nz, vl) == 0) {
                        break;
                    }

                    vbool32_t m_z = __riscv_vmseq_vx_i32m1_b32(vb, 0, vl);
                    vint32m1_t vb_safe = __riscv_vmerge_vxm_i32m1(vb, 1, m_z, vl);
                    vint32m1_t vrem = __riscv_vrem_vv_i32m1(va, vb_safe, vl);

                    va = __riscv_vmerge_vvm_i32m1(va, vb, m_nz, vl);
                    vb = __riscv_vmerge_vvm_i32m1(vb, vrem, m_nz, vl);
                }

                __riscv_vse32_v_i32m1(&out[i][j], va, vl);
                produced += (int)vl;

                j += (int)vl;
            }
        }

        for (int edge = 0; edge < cols; ++edge) {
            if (cols >= 3 && edge > 0 && edge < cols - 1) {
                continue;
            }

            int j = edge;
            int r0 = (i > 0) ? (i - 1) : i;
            int r1 = (i + 1 < rows) ? (i + 1) : i;
            int c0 = (j > 0) ? (j - 1) : j;
            int c1 = (j + 1 < cols) ? (j + 1) : j;

            long long neigh = 0;
            for (int r = r0; r <= r1; ++r) {
                for (int c = c0; c <= c1; ++c) {
                    if (r != i || c != j) {
                        long long v = in[r][c];
                        if (v < 0) {
                            v = -v;
                        }
                        neigh += v;
                    }
                }
            }

            int a = mod_cur[j] + 1;
            int b = (int)(neigh % (long long)MOD) + 1;

            if (a < b) {
                int t = a;
                a = b;
                b = t;
            }

            while (b != 0) {
                int rem = a % b;
                a = b;
                b = rem;
            }

            out[i][j] = a;
            produced++;
        }
    }

    return produced;
}
