/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3117
 * Dataset record id: teacher::codenet_7591018000b9bfc5_variant_b::grounded_direct_v1
 * sample_id: codenet_7591018000b9bfc5_variant_b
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
void prime_weighted_box_filter(int rows, int cols, const int src[rows][cols], int dst[rows][cols], int sieve_limit)
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    if (sieve_limit < 2) {
        sieve_limit = 2;
    }
    if (sieve_limit > 200000) {
        sieve_limit = 200000;
    }

    unsigned char composite[sieve_limit + 1];
    int primes[sieve_limit + 1];
    int prime_count = 0;

    for (int i = 0; i <= sieve_limit; ++i) {
        composite[i] = 0;
    }

    for (int x = 2; x <= sieve_limit; ++x) {
        if (!composite[x]) {
            primes[prime_count] = x;
            ++prime_count;
        }

        for (int j = 0; j < prime_count; ++j) {
            long long prod = (long long)x * (long long)primes[j];
            if (prod > sieve_limit) {
                break;
            }
            composite[(int)prod] = 1;
            if (x % primes[j] == 0) {
                break;
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int accum = 0;
            int weight_sum = 0;

            for (int rr = r - 1; rr <= r + 1; ++rr) {
                if (rr < 0 || rr >= rows) {
                    continue;
                }

                const int *row_ptr = src[rr];
                for (int cc = c - 1; cc <= c + 1; ++cc) {
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }

                    int v = row_ptr[cc];
                    int mag = v < 0 ? -v : v;
                    int w = 1;

                    if (mag >= 2 && mag <= sieve_limit && !composite[mag]) {
                        w = 3;
                    } else if (rr == r || cc == c) {
                        w = 2;
                    }

                    accum += v * w;
                    weight_sum += w;
                }
            }

            dst[r][c] = (weight_sum == 0) ? 0 : (accum / weight_sum);
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void prime_weighted_box_filter(int rows, int cols, const int src[rows][cols], int dst[rows][cols], int sieve_limit)
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    if (sieve_limit < 2) {
        sieve_limit = 2;
    }
    if (sieve_limit > 200000) {
        sieve_limit = 200000;
    }

    unsigned char composite[sieve_limit + 1];
    int primes[sieve_limit + 1];
    int prime_count = 0;

    for (int i = 0; i <= sieve_limit; ++i) {
        composite[i] = 0;
    }

    for (int x = 2; x <= sieve_limit; ++x) {
        if (!composite[x]) {
            primes[prime_count] = x;
            ++prime_count;
        }
        for (int j = 0; j < prime_count; ++j) {
            long long prod = (long long)x * (long long)primes[j];
            if (prod > sieve_limit) {
                break;
            }
            composite[(int)prod] = 1;
            if (x % primes[j] == 0) {
                break;
            }
        }
    }

    if (rows < 3 || cols < 3) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                int accum = 0;
                int weight_sum = 0;
                for (int rr = r - 1; rr <= r + 1; ++rr) {
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }
                    const int *row_ptr = src[rr];
                    for (int cc = c - 1; cc <= c + 1; ++cc) {
                        if (cc < 0 || cc >= cols) {
                            continue;
                        }
                        int v = row_ptr[cc];
                        int mag = v < 0 ? -v : v;
                        int w = 1;
                        if (mag >= 2 && mag <= sieve_limit && !composite[mag]) {
                            w = 3;
                        } else if (rr == r || cc == c) {
                            w = 2;
                        }
                        accum += v * w;
                        weight_sum += w;
                    }
                }
                dst[r][c] = (weight_sum == 0) ? 0 : (accum / weight_sum);
            }
        }
        return;
    }

    for (int c = 0; c < cols; ++c) {
        int accum_top = 0, weight_top = 0;
        for (int rr = 0; rr <= 1; ++rr) {
            const int *row_ptr = src[rr];
            for (int cc = c - 1; cc <= c + 1; ++cc) {
                if (cc < 0 || cc >= cols) {
                    continue;
                }
                int v = row_ptr[cc];
                int mag = v < 0 ? -v : v;
                int w = 1;
                if (mag >= 2 && mag <= sieve_limit && !composite[mag]) {
                    w = 3;
                } else if (rr == 0 || cc == c) {
                    w = 2;
                }
                accum_top += v * w;
                weight_top += w;
            }
        }
        dst[0][c] = (weight_top == 0) ? 0 : (accum_top / weight_top);

        int accum_bot = 0, weight_bot = 0;
        for (int rr = rows - 2; rr <= rows - 1; ++rr) {
            const int *row_ptr = src[rr];
            for (int cc = c - 1; cc <= c + 1; ++cc) {
                if (cc < 0 || cc >= cols) {
                    continue;
                }
                int v = row_ptr[cc];
                int mag = v < 0 ? -v : v;
                int w = 1;
                if (mag >= 2 && mag <= sieve_limit && !composite[mag]) {
                    w = 3;
                } else if (rr == rows - 1 || cc == c) {
                    w = 2;
                }
                accum_bot += v * w;
                weight_bot += w;
            }
        }
        dst[rows - 1][c] = (weight_bot == 0) ? 0 : (accum_bot / weight_bot);
    }

    for (int r = 1; r < rows - 1; ++r) {
        int accum_l = 0, weight_l = 0;
        for (int rr = r - 1; rr <= r + 1; ++rr) {
            const int *row_ptr = src[rr];
            for (int cc = 0; cc <= 1; ++cc) {
                int v = row_ptr[cc];
                int mag = v < 0 ? -v : v;
                int w = 1;
                if (mag >= 2 && mag <= sieve_limit && !composite[mag]) {
                    w = 3;
                } else if (rr == r || cc == 0) {
                    w = 2;
                }
                accum_l += v * w;
                weight_l += w;
            }
        }
        dst[r][0] = (weight_l == 0) ? 0 : (accum_l / weight_l);

        int accum_r = 0, weight_r = 0;
        for (int rr = r - 1; rr <= r + 1; ++rr) {
            const int *row_ptr = src[rr];
            for (int cc = cols - 2; cc <= cols - 1; ++cc) {
                int v = row_ptr[cc];
                int mag = v < 0 ? -v : v;
                int w = 1;
                if (mag >= 2 && mag <= sieve_limit && !composite[mag]) {
                    w = 3;
                } else if (rr == r || cc == cols - 1) {
                    w = 2;
                }
                accum_r += v * w;
                weight_r += w;
            }
        }
        dst[r][cols - 1] = (weight_r == 0) ? 0 : (accum_r / weight_r);
    }

    for (int r = 1; r < rows - 1; ++r) {
        const int *row_m = src[r - 1];
        const int *row_0 = src[r];
        const int *row_p = src[r + 1];

        int c = 1;
        while (c <= cols - 2) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));
            size_t vl8 = __riscv_vsetvl_e8mf4(vl);

            vint32m1_t v00 = __riscv_vle32_v_i32m1(&row_m[c - 1], vl);
            vint32m1_t v01 = __riscv_vle32_v_i32m1(&row_m[c], vl);
            vint32m1_t v02 = __riscv_vle32_v_i32m1(&row_m[c + 1], vl);
            vint32m1_t v10 = __riscv_vle32_v_i32m1(&row_0[c - 1], vl);
            vint32m1_t v11 = __riscv_vle32_v_i32m1(&row_0[c], vl);
            vint32m1_t v12 = __riscv_vle32_v_i32m1(&row_0[c + 1], vl);
            vint32m1_t v20 = __riscv_vle32_v_i32m1(&row_p[c - 1], vl);
            vint32m1_t v21 = __riscv_vle32_v_i32m1(&row_p[c], vl);
            vint32m1_t v22 = __riscv_vle32_v_i32m1(&row_p[c + 1], vl);

            vint32m1_t cross_sum = __riscv_vadd_vv_i32m1(v01, v10, vl);
            cross_sum = __riscv_vadd_vv_i32m1(cross_sum, v11, vl);
            cross_sum = __riscv_vadd_vv_i32m1(cross_sum, v12, vl);
            cross_sum = __riscv_vadd_vv_i32m1(cross_sum, v21, vl);

            vint32m1_t diag_sum = __riscv_vadd_vv_i32m1(v00, v02, vl);
            diag_sum = __riscv_vadd_vv_i32m1(diag_sum, v20, vl);
            diag_sum = __riscv_vadd_vv_i32m1(diag_sum, v22, vl);

            vint32m1_t vacc = __riscv_vadd_vv_i32m1(__riscv_vmul_vx_i32m1(cross_sum, 2, vl), diag_sum, vl);
            vint32m1_t vwsum = __riscv_vmv_v_x_i32m1(14, vl);

            const uint8_t *comp8 = (const uint8_t *)composite;
            const uint32_t lim = (uint32_t)sieve_limit;

            {
                vint32m1_t sign = __riscv_vsra_vx_i32m1(v01, 31, vl);
                vint32m1_t ax = __riscv_vxor_vv_i32m1(v01, sign, vl);
                vuint32m1_t mag = __riscv_vreinterpret_v_i32m1_u32m1(__riscv_vsub_vv_i32m1(ax, sign, vl));
                vbool32_t m_in = __riscv_vmsgeu_vx_u32m1_b32(mag, 2u, vl);
                m_in = __riscv_vmand_mm_b32(m_in, __riscv_vmsleu_vx_u32m1_b32(mag, lim, vl), vl);
                vuint8mf4_t flag = __riscv_vluxei32_v_u8mf4_m(m_in, comp8, mag, vl8);
                vbool32_t m_p = __riscv_vmand_mm_b32(m_in, __riscv_vmseq_vx_u8mf4_b32(flag, 0, vl8), vl);
                vacc = __riscv_vadd_vv_i32m1_m(m_p, vacc, v01, vl);
                vwsum = __riscv_vadd_vx_i32m1_m(m_p, vwsum, 1, vl);
            }
            {
                vint32m1_t sign = __riscv_vsra_vx_i32m1(v10, 31, vl);
                vint32m1_t ax = __riscv_vxor_vv_i32m1(v10, sign, vl);
                vuint32m1_t mag = __riscv_vreinterpret_v_i32m1_u32m1(__riscv_vsub_vv_i32m1(ax, sign, vl));
                vbool32_t m_in = __riscv_vmsgeu_vx_u32m1_b32(mag, 2u, vl);
                m_in = __riscv_vmand_mm_b32(m_in, __riscv_vmsleu_vx_u32m1_b32(mag, lim, vl), vl);
                vuint8mf4_t flag = __riscv_vluxei32_v_u8mf4_m(m_in, comp8, mag, vl8);
                vbool32_t m_p = __riscv_vmand_mm_b32(m_in, __riscv_vmseq_vx_u8mf4_b32(flag, 0, vl8), vl);
                vacc = __riscv_vadd_vv_i32m1_m(m_p, vacc, v10, vl);
                vwsum = __riscv_vadd_vx_i32m1_m(m_p, vwsum, 1, vl);
            }
            {
                vint32m1_t sign = __riscv_vsra_vx_i32m1(v11, 31, vl);
                vint32m1_t ax = __riscv_vxor_vv_i32m1(v11, sign, vl);
                vuint32m1_t mag = __riscv_vreinterpret_v_i32m1_u32m1(__riscv_vsub_vv_i32m1(ax, sign, vl));
                vbool32_t m_in = __riscv_vmsgeu_vx_u32m1_b32(mag, 2u, vl);
                m_in = __riscv_vmand_mm_b32(m_in, __riscv_vmsleu_vx_u32m1_b32(mag, lim, vl), vl);
                vuint8mf4_t flag = __riscv_vluxei32_v_u8mf4_m(m_in, comp8, mag, vl8);
                vbool32_t m_p = __riscv_vmand_mm_b32(m_in, __riscv_vmseq_vx_u8mf4_b32(flag, 0, vl8), vl);
                vacc = __riscv_vadd_vv_i32m1_m(m_p, vacc, v11, vl);
                vwsum = __riscv_vadd_vx_i32m1_m(m_p, vwsum, 1, vl);
            }
            {
                vint32m1_t sign = __riscv_vsra_vx_i32m1(v12, 31, vl);
                vint32m1_t ax = __riscv_vxor_vv_i32m1(v12, sign, vl);
                vuint32m1_t mag = __riscv_vreinterpret_v_i32m1_u32m1(__riscv_vsub_vv_i32m1(ax, sign, vl));
                vbool32_t m_in = __riscv_vmsgeu_vx_u32m1_b32(mag, 2u, vl);
                m_in = __riscv_vmand_mm_b32(m_in, __riscv_vmsleu_vx_u32m1_b32(mag, lim, vl), vl);
                vuint8mf4_t flag = __riscv_vluxei32_v_u8mf4_m(m_in, comp8, mag, vl8);
                vbool32_t m_p = __riscv_vmand_mm_b32(m_in, __riscv_vmseq_vx_u8mf4_b32(flag, 0, vl8), vl);
                vacc = __riscv_vadd_vv_i32m1_m(m_p, vacc, v12, vl);
                vwsum = __riscv_vadd_vx_i32m1_m(m_p, vwsum, 1, vl);
            }
            {
                vint32m1_t sign = __riscv_vsra_vx_i32m1(v21, 31, vl);
                vint32m1_t ax = __riscv_vxor_vv_i32m1(v21, sign, vl);
                vuint32m1_t mag = __riscv_vreinterpret_v_i32m1_u32m1(__riscv_vsub_vv_i32m1(ax, sign, vl));
                vbool32_t m_in = __riscv_vmsgeu_vx_u32m1_b32(mag, 2u, vl);
                m_in = __riscv_vmand_mm_b32(m_in, __riscv_vmsleu_vx_u32m1_b32(mag, lim, vl), vl);
                vuint8mf4_t flag = __riscv_vluxei32_v_u8mf4_m(m_in, comp8, mag, vl8);
                vbool32_t m_p = __riscv_vmand_mm_b32(m_in, __riscv_vmseq_vx_u8mf4_b32(flag, 0, vl8), vl);
                vacc = __riscv_vadd_vv_i32m1_m(m_p, vacc, v21, vl);
                vwsum = __riscv_vadd_vx_i32m1_m(m_p, vwsum, 1, vl);
            }

            {
                vint32m1_t sign = __riscv_vsra_vx_i32m1(v00, 31, vl);
                vint32m1_t ax = __riscv_vxor_vv_i32m1(v00, sign, vl);
                vuint32m1_t mag = __riscv_vreinterpret_v_i32m1_u32m1(__riscv_vsub_vv_i32m1(ax, sign, vl));
                vbool32_t m_in = __riscv_vmsgeu_vx_u32m1_b32(mag, 2u, vl);
                m_in = __riscv_vmand_mm_b32(m_in, __riscv_vmsleu_vx_u32m1_b32(mag, lim, vl), vl);
                vuint8mf4_t flag = __riscv_vluxei32_v_u8mf4_m(m_in, comp8, mag, vl8);
                vbool32_t m_p = __riscv_vmand_mm_b32(m_in, __riscv_vmseq_vx_u8mf4_b32(flag, 0, vl8), vl);
                vacc = __riscv_vadd_vv_i32m1_m(m_p, vacc, __riscv_vmul_vx_i32m1(v00, 2, vl), vl);
                vwsum = __riscv_vadd_vx_i32m1_m(m_p, vwsum, 2, vl);
            }
            {
                vint32m1_t sign = __riscv_vsra_vx_i32m1(v02, 31, vl);
                vint32m1_t ax = __riscv_vxor_vv_i32m1(v02, sign, vl);
                vuint32m1_t mag = __riscv_vreinterpret_v_i32m1_u32m1(__riscv_vsub_vv_i32m1(ax, sign, vl));
                vbool32_t m_in = __riscv_vmsgeu_vx_u32m1_b32(mag, 2u, vl);
                m_in = __riscv_vmand_mm_b32(m_in, __riscv_vmsleu_vx_u32m1_b32(mag, lim, vl), vl);
                vuint8mf4_t flag = __riscv_vluxei32_v_u8mf4_m(m_in, comp8, mag, vl8);
                vbool32_t m_p = __riscv_vmand_mm_b32(m_in, __riscv_vmseq_vx_u8mf4_b32(flag, 0, vl8), vl);
                vacc = __riscv_vadd_vv_i32m1_m(m_p, vacc, __riscv_vmul_vx_i32m1(v02, 2, vl), vl);
                vwsum = __riscv_vadd_vx_i32m1_m(m_p, vwsum, 2, vl);
            }
            {
                vint32m1_t sign = __riscv_vsra_vx_i32m1(v20, 31, vl);
                vint32m1_t ax = __riscv_vxor_vv_i32m1(v20, sign, vl);
                vuint32m1_t mag = __riscv_vreinterpret_v_i32m1_u32m1(__riscv_vsub_vv_i32m1(ax, sign, vl));
                vbool32_t m_in = __riscv_vmsgeu_vx_u32m1_b32(mag, 2u, vl);
                m_in = __riscv_vmand_mm_b32(m_in, __riscv_vmsleu_vx_u32m1_b32(mag, lim, vl), vl);
                vuint8mf4_t flag = __riscv_vluxei32_v_u8mf4_m(m_in, comp8, mag, vl8);
                vbool32_t m_p = __riscv_vmand_mm_b32(m_in, __riscv_vmseq_vx_u8mf4_b32(flag, 0, vl8), vl);
                vacc = __riscv_vadd_vv_i32m1_m(m_p, vacc, __riscv_vmul_vx_i32m1(v20, 2, vl), vl);
                vwsum = __riscv_vadd_vx_i32m1_m(m_p, vwsum, 2, vl);
            }
            {
                vint32m1_t sign = __riscv_vsra_vx_i32m1(v22, 31, vl);
                vint32m1_t ax = __riscv_vxor_vv_i32m1(v22, sign, vl);
                vuint32m1_t mag = __riscv_vreinterpret_v_i32m1_u32m1(__riscv_vsub_vv_i32m1(ax, sign, vl));
                vbool32_t m_in = __riscv_vmsgeu_vx_u32m1_b32(mag, 2u, vl);
                m_in = __riscv_vmand_mm_b32(m_in, __riscv_vmsleu_vx_u32m1_b32(mag, lim, vl), vl);
                vuint8mf4_t flag = __riscv_vluxei32_v_u8mf4_m(m_in, comp8, mag, vl8);
                vbool32_t m_p = __riscv_vmand_mm_b32(m_in, __riscv_vmseq_vx_u8mf4_b32(flag, 0, vl8), vl);
                vacc = __riscv_vadd_vv_i32m1_m(m_p, vacc, __riscv_vmul_vx_i32m1(v22, 2, vl), vl);
                vwsum = __riscv_vadd_vx_i32m1_m(m_p, vwsum, 2, vl);
            }

            vint32m1_t vout = __riscv_vdiv_vv_i32m1(vacc, vwsum, vl);
            __riscv_vse32_v_i32m1(&dst[r][c], vout, vl);

            c += (int)vl;
        }
    }
}
