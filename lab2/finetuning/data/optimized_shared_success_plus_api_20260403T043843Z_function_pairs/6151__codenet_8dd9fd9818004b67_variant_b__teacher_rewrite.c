/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6151
 * Dataset record id: teacher::codenet_8dd9fd9818004b67_variant_b::whitelist_strict_v1
 * sample_id: codenet_8dd9fd9818004b67_variant_b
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
void prime_factor_guided_stencil(int rows, int cols, int limit,
                                 const int src[rows][cols],
                                 int dst[rows][cols],
                                 int spf[limit + 1],
                                 int primes[limit + 1]) {
    int prime_count = 0;

    for (int i = 0; i <= limit; ++i) {
        spf[i] = i;
    }
    if (limit >= 0) {
        spf[0] = 0;
    }
    if (limit >= 1) {
        spf[1] = 1;
    }

    for (int i = 2; i <= limit; ++i) {
        if (spf[i] == i) {
            primes[prime_count++] = i;
        }
        for (int j = 0; j < prime_count; ++j) {
            int p = primes[j];
            long long v = (long long)i * (long long)p;
            if (v > limit) {
                break;
            }
            spf[(int)v] = p;
            if (p == spf[i]) {
                break;
            }
        }
    }

    for (int br = 0; br < rows; br += 4) {
        int r_end = br + 4 < rows ? br + 4 : rows;
        for (int bc = 0; bc < cols; bc += 4) {
            int c_end = bc + 4 < cols ? bc + 4 : cols;
            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int acc = 0;
                    for (int dr = -1; dr <= 1; ++dr) {
                        int nr = r + dr;
                        if (nr < 0 || nr >= rows) {
                            continue;
                        }
                        for (int dc = -1; dc <= 1; ++dc) {
                            int nc = c + dc;
                            if (nc < 0 || nc >= cols) {
                                continue;
                            }
                            int v = src[nr][nc];
                            int x = v < 0 ? -v : v;
                            if (x > limit) {
                                x = limit;
                            }
                            if (x >= 2) {
                                int p = spf[x];
                                if ((p & 1) == 0) {
                                    acc += v;
                                } else {
                                    acc += v / p;
                                }
                            } else {
                                acc += v;
                            }
                        }
                    }

                    int center = src[r][c];
                    int cx = center < 0 ? -center : center;
                    if (cx > limit) {
                        cx = limit;
                    }
                    if (cx >= 2 && spf[cx] == cx) {
                        dst[r][c] = acc - center;
                    } else {
                        dst[r][c] = acc;
                    }
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void prime_factor_guided_stencil(int rows, int cols, int limit, const int src[rows][cols], int dst[rows][cols], int spf[limit + 1], int primes[limit + 1])
{
    int prime_count = 0;

    for (int i = 0; i <= limit; ++i) {
        spf[i] = i;
    }
    if (limit >= 0) {
        spf[0] = 0;
    }
    if (limit >= 1) {
        spf[1] = 1;
    }

    for (int i = 2; i <= limit; ++i) {
        if (spf[i] == i) {
            primes[prime_count++] = i;
        }
        for (int j = 0; j < prime_count; ++j) {
            int p = primes[j];
            long long v = (long long)i * (long long)p;
            if (v > limit) {
                break;
            }
            spf[(int)v] = p;
            if (p == spf[i]) {
                break;
            }
        }
    }

    if (rows <= 0 || cols <= 0) {
        return;
    }

    const int32_t *restrict spf32 = (const int32_t *)spf;

    if (rows < 3 || cols < 3) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                int acc = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int nr = r + dr;
                    if (nr < 0 || nr >= rows) {
                        continue;
                    }
                    for (int dc = -1; dc <= 1; ++dc) {
                        int nc = c + dc;
                        if (nc < 0 || nc >= cols) {
                            continue;
                        }
                        int v = src[nr][nc];
                        int x = v < 0 ? -v : v;
                        if (x > limit) {
                            x = limit;
                        }
                        if (x >= 2) {
                            int p = spf[x];
                            if ((p & 1) == 0) {
                                acc += v;
                            } else {
                                acc += v / p;
                            }
                        } else {
                            acc += v;
                        }
                    }
                }

                int center = src[r][c];
                int cx = center < 0 ? -center : center;
                if (cx > limit) {
                    cx = limit;
                }
                if (cx >= 2 && spf[cx] == cx) {
                    dst[r][c] = acc - center;
                } else {
                    dst[r][c] = acc;
                }
            }
        }
        return;
    }

    for (int r = 0; r < rows; ++r) {
        if (r == 0 || r == rows - 1) {
            for (int c = 0; c < cols; ++c) {
                int acc = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int nr = r + dr;
                    if (nr < 0 || nr >= rows) {
                        continue;
                    }
                    for (int dc = -1; dc <= 1; ++dc) {
                        int nc = c + dc;
                        if (nc < 0 || nc >= cols) {
                            continue;
                        }
                        int v = src[nr][nc];
                        int x = v < 0 ? -v : v;
                        if (x > limit) {
                            x = limit;
                        }
                        if (x >= 2) {
                            int p = spf[x];
                            if ((p & 1) == 0) {
                                acc += v;
                            } else {
                                acc += v / p;
                            }
                        } else {
                            acc += v;
                        }
                    }
                }

                int center = src[r][c];
                int cx = center < 0 ? -center : center;
                if (cx > limit) {
                    cx = limit;
                }
                if (cx >= 2 && spf[cx] == cx) {
                    dst[r][c] = acc - center;
                } else {
                    dst[r][c] = acc;
                }
            }
            continue;
        }

        for (int pass = 0; pass < 2; ++pass) {
            int c = (pass == 0) ? 0 : (cols - 1);
            int acc = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int nr = r + dr;
                if (nr < 0 || nr >= rows) {
                    continue;
                }
                for (int dc = -1; dc <= 1; ++dc) {
                    int nc = c + dc;
                    if (nc < 0 || nc >= cols) {
                        continue;
                    }
                    int v = src[nr][nc];
                    int x = v < 0 ? -v : v;
                    if (x > limit) {
                        x = limit;
                    }
                    if (x >= 2) {
                        int p = spf[x];
                        if ((p & 1) == 0) {
                            acc += v;
                        } else {
                            acc += v / p;
                        }
                    } else {
                        acc += v;
                    }
                }
            }

            int center = src[r][c];
            int cx = center < 0 ? -center : center;
            if (cx > limit) {
                cx = limit;
            }
            if (cx >= 2 && spf[cx] == cx) {
                dst[r][c] = acc - center;
            } else {
                dst[r][c] = acc;
            }
        }

        const int32_t *restrict row_m1 = (const int32_t *)&src[r - 1][0];
        const int32_t *restrict row_0 = (const int32_t *)&src[r][0];
        const int32_t *restrict row_p1 = (const int32_t *)&src[r + 1][0];

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

            vint32m1_t v00 = __riscv_vle32_v_i32m1(row_m1 + (c - 1), vl);
            vint32m1_t v01 = __riscv_vle32_v_i32m1(row_m1 + c, vl);
            vint32m1_t v02 = __riscv_vle32_v_i32m1(row_m1 + (c + 1), vl);
            vint32m1_t v10 = __riscv_vle32_v_i32m1(row_0 + (c - 1), vl);
            vint32m1_t v11 = __riscv_vle32_v_i32m1(row_0 + c, vl);
            vint32m1_t v12 = __riscv_vle32_v_i32m1(row_0 + (c + 1), vl);
            vint32m1_t v20 = __riscv_vle32_v_i32m1(row_p1 + (c - 1), vl);
            vint32m1_t v21 = __riscv_vle32_v_i32m1(row_p1 + c, vl);
            vint32m1_t v22 = __riscv_vle32_v_i32m1(row_p1 + (c + 1), vl);

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vacc = vzero;
            vacc = __riscv_vadd_vv_i32m1(vacc, v00, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, v01, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, v02, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, v10, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, v11, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, v12, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, v20, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, v21, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, v22, vl);

            {
                const vint32m1_t vv = v00;
                const vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vv, 0, vl);
                const vint32m1_t vneg = __riscv_vsub_vv_i32m1(vzero, vv, vl);
                vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vv, vneg, mneg, vl);
                vabs = __riscv_vmin_vx_i32m1(vabs, limit, vl);
                const vbool32_t mge2 = __riscv_vmsge_vx_i32m1_b32(vabs, 2, vl);
                const vuint32m1_t vidx_bytes =
                    __riscv_vmul_vx_u32m1(__riscv_vreinterpret_v_i32m1_u32m1(vabs), (uint32_t)sizeof(int32_t), vl);
                const vint32m1_t vp = __riscv_vloxei32_v_i32m1(spf32, vidx_bytes, vl);
                const vbool32_t modd = __riscv_vmsne_vx_i32m1_b32(__riscv_vand_vx_i32m1(vp, 1, vl), 0, vl);
                const vbool32_t mneed = __riscv_vmand_mm_b32(mge2, modd, vl);
                const vint32m1_t vp_safe =
                    __riscv_vmerge_vxm_i32m1(vp, 1, __riscv_vmnot_m_b32(mneed, vl), vl);
                const vint32m1_t vdiv = __riscv_vdiv_vv_i32m1(vv, vp_safe, vl);
                const vint32m1_t vdelta = __riscv_vsub_vv_i32m1(vv, vdiv, vl);
                vacc = __riscv_vsub_vv_i32m1(vacc, vdelta, vl);
            }
            {
                const vint32m1_t vv = v01;
                const vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vv, 0, vl);
                const vint32m1_t vneg = __riscv_vsub_vv_i32m1(vzero, vv, vl);
                vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vv, vneg, mneg, vl);
                vabs = __riscv_vmin_vx_i32m1(vabs, limit, vl);
                const vbool32_t mge2 = __riscv_vmsge_vx_i32m1_b32(vabs, 2, vl);
                const vuint32m1_t vidx_bytes =
                    __riscv_vmul_vx_u32m1(__riscv_vreinterpret_v_i32m1_u32m1(vabs), (uint32_t)sizeof(int32_t), vl);
                const vint32m1_t vp = __riscv_vloxei32_v_i32m1(spf32, vidx_bytes, vl);
                const vbool32_t modd = __riscv_vmsne_vx_i32m1_b32(__riscv_vand_vx_i32m1(vp, 1, vl), 0, vl);
                const vbool32_t mneed = __riscv_vmand_mm_b32(mge2, modd, vl);
                const vint32m1_t vp_safe =
                    __riscv_vmerge_vxm_i32m1(vp, 1, __riscv_vmnot_m_b32(mneed, vl), vl);
                const vint32m1_t vdiv = __riscv_vdiv_vv_i32m1(vv, vp_safe, vl);
                const vint32m1_t vdelta = __riscv_vsub_vv_i32m1(vv, vdiv, vl);
                vacc = __riscv_vsub_vv_i32m1(vacc, vdelta, vl);
            }
            {
                const vint32m1_t vv = v02;
                const vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vv, 0, vl);
                const vint32m1_t vneg = __riscv_vsub_vv_i32m1(vzero, vv, vl);
                vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vv, vneg, mneg, vl);
                vabs = __riscv_vmin_vx_i32m1(vabs, limit, vl);
                const vbool32_t mge2 = __riscv_vmsge_vx_i32m1_b32(vabs, 2, vl);
                const vuint32m1_t vidx_bytes =
                    __riscv_vmul_vx_u32m1(__riscv_vreinterpret_v_i32m1_u32m1(vabs), (uint32_t)sizeof(int32_t), vl);
                const vint32m1_t vp = __riscv_vloxei32_v_i32m1(spf32, vidx_bytes, vl);
                const vbool32_t modd = __riscv_vmsne_vx_i32m1_b32(__riscv_vand_vx_i32m1(vp, 1, vl), 0, vl);
                const vbool32_t mneed = __riscv_vmand_mm_b32(mge2, modd, vl);
                const vint32m1_t vp_safe =
                    __riscv_vmerge_vxm_i32m1(vp, 1, __riscv_vmnot_m_b32(mneed, vl), vl);
                const vint32m1_t vdiv = __riscv_vdiv_vv_i32m1(vv, vp_safe, vl);
                const vint32m1_t vdelta = __riscv_vsub_vv_i32m1(vv, vdiv, vl);
                vacc = __riscv_vsub_vv_i32m1(vacc, vdelta, vl);
            }
            {
                const vint32m1_t vv = v10;
                const vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vv, 0, vl);
                const vint32m1_t vneg = __riscv_vsub_vv_i32m1(vzero, vv, vl);
                vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vv, vneg, mneg, vl);
                vabs = __riscv_vmin_vx_i32m1(vabs, limit, vl);
                const vbool32_t mge2 = __riscv_vmsge_vx_i32m1_b32(vabs, 2, vl);
                const vuint32m1_t vidx_bytes =
                    __riscv_vmul_vx_u32m1(__riscv_vreinterpret_v_i32m1_u32m1(vabs), (uint32_t)sizeof(int32_t), vl);
                const vint32m1_t vp = __riscv_vloxei32_v_i32m1(spf32, vidx_bytes, vl);
                const vbool32_t modd = __riscv_vmsne_vx_i32m1_b32(__riscv_vand_vx_i32m1(vp, 1, vl), 0, vl);
                const vbool32_t mneed = __riscv_vmand_mm_b32(mge2, modd, vl);
                const vint32m1_t vp_safe =
                    __riscv_vmerge_vxm_i32m1(vp, 1, __riscv_vmnot_m_b32(mneed, vl), vl);
                const vint32m1_t vdiv = __riscv_vdiv_vv_i32m1(vv, vp_safe, vl);
                const vint32m1_t vdelta = __riscv_vsub_vv_i32m1(vv, vdiv, vl);
                vacc = __riscv_vsub_vv_i32m1(vacc, vdelta, vl);
            }
            {
                const vint32m1_t vv = v11;
                const vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vv, 0, vl);
                const vint32m1_t vneg = __riscv_vsub_vv_i32m1(vzero, vv, vl);
                vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vv, vneg, mneg, vl);
                vabs = __riscv_vmin_vx_i32m1(vabs, limit, vl);
                const vbool32_t mge2 = __riscv_vmsge_vx_i32m1_b32(vabs, 2, vl);
                const vuint32m1_t vidx_bytes =
                    __riscv_vmul_vx_u32m1(__riscv_vreinterpret_v_i32m1_u32m1(vabs), (uint32_t)sizeof(int32_t), vl);
                const vint32m1_t vp = __riscv_vloxei32_v_i32m1(spf32, vidx_bytes, vl);
                const vbool32_t modd = __riscv_vmsne_vx_i32m1_b32(__riscv_vand_vx_i32m1(vp, 1, vl), 0, vl);
                const vbool32_t mneed = __riscv_vmand_mm_b32(mge2, modd, vl);
                const vint32m1_t vp_safe =
                    __riscv_vmerge_vxm_i32m1(vp, 1, __riscv_vmnot_m_b32(mneed, vl), vl);
                const vint32m1_t vdiv = __riscv_vdiv_vv_i32m1(vv, vp_safe, vl);
                const vint32m1_t vdelta = __riscv_vsub_vv_i32m1(vv, vdiv, vl);
                vacc = __riscv_vsub_vv_i32m1(vacc, vdelta, vl);
            }
            {
                const vint32m1_t vv = v12;
                const vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vv, 0, vl);
                const vint32m1_t vneg = __riscv_vsub_vv_i32m1(vzero, vv, vl);
                vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vv, vneg, mneg, vl);
                vabs = __riscv_vmin_vx_i32m1(vabs, limit, vl);
                const vbool32_t mge2 = __riscv_vmsge_vx_i32m1_b32(vabs, 2, vl);
                const vuint32m1_t vidx_bytes =
                    __riscv_vmul_vx_u32m1(__riscv_vreinterpret_v_i32m1_u32m1(vabs), (uint32_t)sizeof(int32_t), vl);
                const vint32m1_t vp = __riscv_vloxei32_v_i32m1(spf32, vidx_bytes, vl);
                const vbool32_t modd = __riscv_vmsne_vx_i32m1_b32(__riscv_vand_vx_i32m1(vp, 1, vl), 0, vl);
                const vbool32_t mneed = __riscv_vmand_mm_b32(mge2, modd, vl);
                const vint32m1_t vp_safe =
                    __riscv_vmerge_vxm_i32m1(vp, 1, __riscv_vmnot_m_b32(mneed, vl), vl);
                const vint32m1_t vdiv = __riscv_vdiv_vv_i32m1(vv, vp_safe, vl);
                const vint32m1_t vdelta = __riscv_vsub_vv_i32m1(vv, vdiv, vl);
                vacc = __riscv_vsub_vv_i32m1(vacc, vdelta, vl);
            }
            {
                const vint32m1_t vv = v20;
                const vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vv, 0, vl);
                const vint32m1_t vneg = __riscv_vsub_vv_i32m1(vzero, vv, vl);
                vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vv, vneg, mneg, vl);
                vabs = __riscv_vmin_vx_i32m1(vabs, limit, vl);
                const vbool32_t mge2 = __riscv_vmsge_vx_i32m1_b32(vabs, 2, vl);
                const vuint32m1_t vidx_bytes =
                    __riscv_vmul_vx_u32m1(__riscv_vreinterpret_v_i32m1_u32m1(vabs), (uint32_t)sizeof(int32_t), vl);
                const vint32m1_t vp = __riscv_vloxei32_v_i32m1(spf32, vidx_bytes, vl);
                const vbool32_t modd = __riscv_vmsne_vx_i32m1_b32(__riscv_vand_vx_i32m1(vp, 1, vl), 0, vl);
                const vbool32_t mneed = __riscv_vmand_mm_b32(mge2, modd, vl);
                const vint32m1_t vp_safe =
                    __riscv_vmerge_vxm_i32m1(vp, 1, __riscv_vmnot_m_b32(mneed, vl), vl);
                const vint32m1_t vdiv = __riscv_vdiv_vv_i32m1(vv, vp_safe, vl);
                const vint32m1_t vdelta = __riscv_vsub_vv_i32m1(vv, vdiv, vl);
                vacc = __riscv_vsub_vv_i32m1(vacc, vdelta, vl);
            }
            {
                const vint32m1_t vv = v21;
                const vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vv, 0, vl);
                const vint32m1_t vneg = __riscv_vsub_vv_i32m1(vzero, vv, vl);
                vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vv, vneg, mneg, vl);
                vabs = __riscv_vmin_vx_i32m1(vabs, limit, vl);
                const vbool32_t mge2 = __riscv_vmsge_vx_i32m1_b32(vabs, 2, vl);
                const vuint32m1_t vidx_bytes =
                    __riscv_vmul_vx_u32m1(__riscv_vreinterpret_v_i32m1_u32m1(vabs), (uint32_t)sizeof(int32_t), vl);
                const vint32m1_t vp = __riscv_vloxei32_v_i32m1(spf32, vidx_bytes, vl);
                const vbool32_t modd = __riscv_vmsne_vx_i32m1_b32(__riscv_vand_vx_i32m1(vp, 1, vl), 0, vl);
                const vbool32_t mneed = __riscv_vmand_mm_b32(mge2, modd, vl);
                const vint32m1_t vp_safe =
                    __riscv_vmerge_vxm_i32m1(vp, 1, __riscv_vmnot_m_b32(mneed, vl), vl);
                const vint32m1_t vdiv = __riscv_vdiv_vv_i32m1(vv, vp_safe, vl);
                const vint32m1_t vdelta = __riscv_vsub_vv_i32m1(vv, vdiv, vl);
                vacc = __riscv_vsub_vv_i32m1(vacc, vdelta, vl);
            }
            {
                const vint32m1_t vv = v22;
                const vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vv, 0, vl);
                const vint32m1_t vneg = __riscv_vsub_vv_i32m1(vzero, vv, vl);
                vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vv, vneg, mneg, vl);
                vabs = __riscv_vmin_vx_i32m1(vabs, limit, vl);
                const vbool32_t mge2 = __riscv_vmsge_vx_i32m1_b32(vabs, 2, vl);
                const vuint32m1_t vidx_bytes =
                    __riscv_vmul_vx_u32m1(__riscv_vreinterpret_v_i32m1_u32m1(vabs), (uint32_t)sizeof(int32_t), vl);
                const vint32m1_t vp = __riscv_vloxei32_v_i32m1(spf32, vidx_bytes, vl);
                const vbool32_t modd = __riscv_vmsne_vx_i32m1_b32(__riscv_vand_vx_i32m1(vp, 1, vl), 0, vl);
                const vbool32_t mneed = __riscv_vmand_mm_b32(mge2, modd, vl);
                const vint32m1_t vp_safe =
                    __riscv_vmerge_vxm_i32m1(vp, 1, __riscv_vmnot_m_b32(mneed, vl), vl);
                const vint32m1_t vdiv = __riscv_vdiv_vv_i32m1(vv, vp_safe, vl);
                const vint32m1_t vdelta = __riscv_vsub_vv_i32m1(vv, vdiv, vl);
                vacc = __riscv_vsub_vv_i32m1(vacc, vdelta, vl);
            }

            const vint32m1_t vcenter = v11;
            const vbool32_t mnegc = __riscv_vmslt_vx_i32m1_b32(vcenter, 0, vl);
            const vint32m1_t vcneg = __riscv_vsub_vv_i32m1(vzero, vcenter, vl);
            vint32m1_t vcabs = __riscv_vmerge_vvm_i32m1(vcenter, vcneg, mnegc, vl);
            vcabs = __riscv_vmin_vx_i32m1(vcabs, limit, vl);

            const vuint32m1_t vidx_c_bytes =
                __riscv_vmul_vx_u32m1(__riscv_vreinterpret_v_i32m1_u32m1(vcabs), (uint32_t)sizeof(int32_t), vl);
            const vint32m1_t vpc = __riscv_vloxei32_v_i32m1(spf32, vidx_c_bytes, vl);
            const vbool32_t mprime =
                __riscv_vmand_mm_b32(__riscv_vmsge_vx_i32m1_b32(vcabs, 2, vl), __riscv_vmseq_vv_i32m1_b32(vpc, vcabs, vl), vl);

            const vint32m1_t vacc_minus_center = __riscv_vsub_vv_i32m1(vacc, vcenter, vl);
            const vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vacc, vacc_minus_center, mprime, vl);
            __riscv_vse32_v_i32m1((int32_t *)&dst[r][c], vout, vl);

            c += (int)vl;
        }
    }
}
