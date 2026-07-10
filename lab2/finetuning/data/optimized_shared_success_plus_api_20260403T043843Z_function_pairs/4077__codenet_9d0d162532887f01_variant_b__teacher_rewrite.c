/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4077
 * Dataset record id: teacher::codenet_9d0d162532887f01_variant_b::grounded_direct_v1
 * sample_id: codenet_9d0d162532887f01_variant_b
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
void prime_weighted_block_stencil(int rows, int cols, const int src[rows][cols], int dst[rows][cols]) {
    if (rows <= 0 || cols <= 0) return;

    int limit = rows > cols ? rows : cols;
    if (limit < 2) limit = 2;

    unsigned char p[limit];
    for (int i = 0; i < limit; ++i) p[i] = 1;
    p[0] = 0;
    p[1] = 0;

    for (int i = 2; i * i < limit; ++i) {
        if (!p[i]) continue;
        for (int j = i * i; j < limit; j += i) {
            p[j] = 0;
        }
    }

    const int block = 4;
    for (int br = 0; br < rows; br += block) {
        int r_end = br + block < rows ? br + block : rows;
        for (int bc = 0; bc < cols; bc += block) {
            int c_end = bc + block < cols ? bc + block : cols;

            for (int r = br; r < r_end; ++r) {
                int r0 = r > 0 ? r - 1 : r;
                int r1 = r + 1 < rows ? r + 1 : r;

                for (int c = bc; c < c_end; ++c) {
                    int c0 = c > 0 ? c - 1 : c;
                    int c1 = c + 1 < cols ? c + 1 : c;
                    int sum = 0;
                    int wsum = 0;

                    for (int rr = r0; rr <= r1; ++rr) {
                        for (int cc = c0; cc <= c1; ++cc) {
                            int w = 1;
                            if (p[rr]) w += 1;
                            if (p[cc]) w += 1;
                            sum += src[rr][cc] * w;
                            wsum += w;
                        }
                    }

                    if (p[r] && p[c]) {
                        sum += src[r][c];
                        wsum += 1;
                    }

                    dst[r][c] = sum / wsum;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void prime_weighted_block_stencil(int rows, int cols, const int src[rows][cols], int dst[rows][cols])
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    int limit = rows > cols ? rows : cols;
    if (limit < 2) {
        limit = 2;
    }

    unsigned char p[limit];
    int i = 0;
    while (i < limit) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(limit - i));
        vuint8m1_t vone = __riscv_vmv_v_x_u8m1(1, vl);
        __riscv_vse8_v_u8m1((unsigned char *)(p + i), vone, vl);
        i += (int)vl;
    }
    p[0] = 0;
    p[1] = 0;

    for (int x = 2; x * x < limit; ++x) {
        if (!p[x]) {
            continue;
        }
        for (int j = x * x; j < limit; j += x) {
            p[j] = 0;
        }
    }

    int p32[limit];
    for (int x = 0; x < limit; ++x) {
        p32[x] = (int)p[x];
    }

    for (int r = 0; r < rows; ++r) {
        int r0 = r > 0 ? r - 1 : r;
        int r1 = r + 1 < rows ? r + 1 : r;

        if (rows < 3 || cols < 3 || r == 0 || r + 1 == rows) {
            for (int c = 0; c < cols; ++c) {
                int c0 = c > 0 ? c - 1 : c;
                int c1 = c + 1 < cols ? c + 1 : c;
                int sum = 0;
                int wsum = 0;

                for (int rr = r0; rr <= r1; ++rr) {
                    for (int cc = c0; cc <= c1; ++cc) {
                        int w = 1;
                        if (p[rr]) {
                            w += 1;
                        }
                        if (p[cc]) {
                            w += 1;
                        }
                        sum += src[rr][cc] * w;
                        wsum += w;
                    }
                }

                if (p[r] && p[c]) {
                    sum += src[r][c];
                    wsum += 1;
                }

                dst[r][c] = sum / wsum;
            }
            continue;
        }

        {
            int c = 0;
            {
                int c0 = 0;
                int c1 = cols > 1 ? 1 : 0;
                int sum = 0;
                int wsum = 0;

                for (int rr = r0; rr <= r1; ++rr) {
                    for (int cc = c0; cc <= c1; ++cc) {
                        int w = 1 + p32[rr] + p32[cc];
                        sum += src[rr][cc] * w;
                        wsum += w;
                    }
                }
                if (p32[r] && p32[c]) {
                    sum += src[r][c];
                    wsum += 1;
                }
                dst[r][c] = sum / wsum;
            }

            if (cols > 2) {
                const int pr = p32[r];
                const int *rowm1 = src[r - 1];
                const int *row0 = src[r];
                const int *rowp1 = src[r + 1];

                const int base_m1 = 1 + p32[r - 1];
                const int base_0 = 1 + p32[r];
                const int base_p1 = 1 + p32[r + 1];

                c = 1;
                while (c < cols - 1) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

                    vint32m1_t v_pL = __riscv_vle32_v_i32m1(p32 + (c - 1), vl);
                    vint32m1_t v_pM = __riscv_vle32_v_i32m1(p32 + c, vl);
                    vint32m1_t v_pR = __riscv_vle32_v_i32m1(p32 + (c + 1), vl);

                    vint32m1_t v_sum = __riscv_vmv_v_x_i32m1(0, vl);
                    vint32m1_t v_wsum = __riscv_vmv_v_x_i32m1(0, vl);

                    {
                        vint32m1_t v_base = __riscv_vmv_v_x_i32m1(base_m1, vl);
                        vint32m1_t wL = __riscv_vadd_vv_i32m1(v_base, v_pL, vl);
                        vint32m1_t wM = __riscv_vadd_vv_i32m1(v_base, v_pM, vl);
                        vint32m1_t wR = __riscv_vadd_vv_i32m1(v_base, v_pR, vl);

                        vint32m1_t sL = __riscv_vle32_v_i32m1(rowm1 + (c - 1), vl);
                        vint32m1_t sM = __riscv_vle32_v_i32m1(rowm1 + c, vl);
                        vint32m1_t sR = __riscv_vle32_v_i32m1(rowm1 + (c + 1), vl);

                        vint32m1_t t0 = __riscv_vmul_vv_i32m1(sL, wL, vl);
                        vint32m1_t t1 = __riscv_vmul_vv_i32m1(sM, wM, vl);
                        vint32m1_t t2 = __riscv_vmul_vv_i32m1(sR, wR, vl);
                        vint32m1_t tsum = __riscv_vadd_vv_i32m1(t0, t1, vl);
                        tsum = __riscv_vadd_vv_i32m1(tsum, t2, vl);
                        v_sum = __riscv_vadd_vv_i32m1(v_sum, tsum, vl);

                        vint32m1_t tw = __riscv_vadd_vv_i32m1(wL, wM, vl);
                        tw = __riscv_vadd_vv_i32m1(tw, wR, vl);
                        v_wsum = __riscv_vadd_vv_i32m1(v_wsum, tw, vl);
                    }
                    {
                        vint32m1_t v_base = __riscv_vmv_v_x_i32m1(base_0, vl);
                        vint32m1_t wL = __riscv_vadd_vv_i32m1(v_base, v_pL, vl);
                        vint32m1_t wM = __riscv_vadd_vv_i32m1(v_base, v_pM, vl);
                        vint32m1_t wR = __riscv_vadd_vv_i32m1(v_base, v_pR, vl);

                        vint32m1_t sL = __riscv_vle32_v_i32m1(row0 + (c - 1), vl);
                        vint32m1_t sM = __riscv_vle32_v_i32m1(row0 + c, vl);
                        vint32m1_t sR = __riscv_vle32_v_i32m1(row0 + (c + 1), vl);

                        vint32m1_t t0 = __riscv_vmul_vv_i32m1(sL, wL, vl);
                        vint32m1_t t1 = __riscv_vmul_vv_i32m1(sM, wM, vl);
                        vint32m1_t t2 = __riscv_vmul_vv_i32m1(sR, wR, vl);
                        vint32m1_t tsum = __riscv_vadd_vv_i32m1(t0, t1, vl);
                        tsum = __riscv_vadd_vv_i32m1(tsum, t2, vl);
                        v_sum = __riscv_vadd_vv_i32m1(v_sum, tsum, vl);

                        vint32m1_t tw = __riscv_vadd_vv_i32m1(wL, wM, vl);
                        tw = __riscv_vadd_vv_i32m1(tw, wR, vl);
                        v_wsum = __riscv_vadd_vv_i32m1(v_wsum, tw, vl);
                    }
                    {
                        vint32m1_t v_base = __riscv_vmv_v_x_i32m1(base_p1, vl);
                        vint32m1_t wL = __riscv_vadd_vv_i32m1(v_base, v_pL, vl);
                        vint32m1_t wM = __riscv_vadd_vv_i32m1(v_base, v_pM, vl);
                        vint32m1_t wR = __riscv_vadd_vv_i32m1(v_base, v_pR, vl);

                        vint32m1_t sL = __riscv_vle32_v_i32m1(rowp1 + (c - 1), vl);
                        vint32m1_t sM = __riscv_vle32_v_i32m1(rowp1 + c, vl);
                        vint32m1_t sR = __riscv_vle32_v_i32m1(rowp1 + (c + 1), vl);

                        vint32m1_t t0 = __riscv_vmul_vv_i32m1(sL, wL, vl);
                        vint32m1_t t1 = __riscv_vmul_vv_i32m1(sM, wM, vl);
                        vint32m1_t t2 = __riscv_vmul_vv_i32m1(sR, wR, vl);
                        vint32m1_t tsum = __riscv_vadd_vv_i32m1(t0, t1, vl);
                        tsum = __riscv_vadd_vv_i32m1(tsum, t2, vl);
                        v_sum = __riscv_vadd_vv_i32m1(v_sum, tsum, vl);

                        vint32m1_t tw = __riscv_vadd_vv_i32m1(wL, wM, vl);
                        tw = __riscv_vadd_vv_i32m1(tw, wR, vl);
                        v_wsum = __riscv_vadd_vv_i32m1(v_wsum, tw, vl);
                    }

                    if (pr) {
                        vbool32_t m_pc = __riscv_vmsne_vx_i32m1_b32(v_pM, 0, vl);
                        vint32m1_t v_center = __riscv_vle32_v_i32m1(row0 + c, vl);
                        v_sum = __riscv_vadd_vv_i32m1_m(m_pc, v_sum, v_center, vl);
                        v_wsum = __riscv_vadd_vx_i32m1_m(m_pc, v_wsum, 1, vl);
                    }

                    vint32m1_t v_out = __riscv_vdiv_vv_i32m1(v_sum, v_wsum, vl);
                    __riscv_vse32_v_i32m1(dst[r] + c, v_out, vl);
                    c += (int)vl;
                }
            }

            c = cols - 1;
            if (c > 0) {
                int c0 = cols - 2;
                int c1 = cols - 1;
                int sum = 0;
                int wsum = 0;

                for (int rr = r0; rr <= r1; ++rr) {
                    for (int cc = c0; cc <= c1; ++cc) {
                        int w = 1 + p32[rr] + p32[cc];
                        sum += src[rr][cc] * w;
                        wsum += w;
                    }
                }
                if (p32[r] && p32[c]) {
                    sum += src[r][c];
                    wsum += 1;
                }
                dst[r][c] = sum / wsum;
            }
        }
    }
}
