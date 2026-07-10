/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4999
 * Dataset record id: teacher::codenet_c3d6c7e376f2d53c_variant_b::grounded_direct_v1
 * sample_id: codenet_c3d6c7e376f2d53c_variant_b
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
int stride_sieve_density(int from, int to, int rows, int cols, unsigned char *mask, int *density) {
    long long total_ll;
    int total;
    int i, j, r, c;
    int active = 0;

    if (mask == 0 || density == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    total_ll = (long long)rows * (long long)cols;
    if (total_ll <= 0 || total_ll > 2147483647LL) {
        return 0;
    }
    total = (int)total_ll;

    if (from < 1) {
        from = 1;
    }
    if (to >= total) {
        to = total - 1;
    }
    if (to < from) {
        for (i = 0; i < total; ++i) {
            mask[i] = 0u;
            density[i] = 0;
        }
        return 0;
    }

    for (i = 0; i < total; ++i) {
        mask[i] = (i >= 2 && i <= to) ? 1u : 0u;
        density[i] = 0;
    }

    for (i = from + 1; i <= to && (long long)i * (long long)i <= to; ++i) {
        if (mask[i] != 0u) {
            for (j = 2; (long long)i * (long long)j <= to; ++j) {
                int idx = i * j;
                mask[idx] = 0u;
            }
        }
    }

    for (r = 0; r < rows; ++r) {
        for (c = 0; c < cols; ++c) {
            int sum = 0;
            int dr, dc;

            for (dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }

                {
                    const unsigned char *row_ptr = mask + rr * cols;
                    for (dc = -1; dc <= 1; ++dc) {
                        int cc = c + dc;
                        if (cc < 0 || cc >= cols) {
                            continue;
                        }
                        sum += (int)row_ptr[cc];
                    }
                }
            }

            density[r * cols + c] = sum;
            if (mask[r * cols + c] != 0u && sum >= 4) {
                ++active;
            }
        }
    }

    return active;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_sieve_density(int from, int to, int rows, int cols, unsigned char *mask, int *density)
{
    long long total_ll;
    int total;
    int i, j, r, c;
    int active = 0;

    if (mask == 0 || density == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    total_ll = (long long)rows * (long long)cols;
    if (total_ll <= 0 || total_ll > 2147483647LL) {
        return 0;
    }
    total = (int)total_ll;

    if (from < 1) {
        from = 1;
    }
    if (to >= total) {
        to = total - 1;
    }
    if (to < from) {
        for (i = 0; i < total; ++i) {
            mask[i] = 0u;
            density[i] = 0;
        }
        return 0;
    }

    for (i = 0; i < total; ++i) {
        mask[i] = (i >= 2 && i <= to) ? 1u : 0u;
        density[i] = 0;
    }

    for (i = from + 1; i <= to && (long long)i * (long long)i <= to; ++i) {
        if (mask[i] != 0u) {
            for (j = 2; (long long)i * (long long)j <= to; ++j) {
                int idx = i * j;
                mask[idx] = 0u;
            }
        }
    }

    if (rows < 3 || cols < 3) {
        for (r = 0; r < rows; ++r) {
            for (c = 0; c < cols; ++c) {
                int sum = 0;
                int dr, dc;
                for (dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }
                    {
                        const unsigned char *row_ptr = mask + rr * cols;
                        for (dc = -1; dc <= 1; ++dc) {
                            int cc = c + dc;
                            if (cc < 0 || cc >= cols) {
                                continue;
                            }
                            sum += (int)row_ptr[cc];
                        }
                    }
                }
                density[r * cols + c] = sum;
                if (mask[r * cols + c] != 0u && sum >= 4) {
                    ++active;
                }
            }
        }
        return active;
    }

    /* rows >= 3 && cols >= 3 */

    /* Top row (r = 0). */
    {
        const unsigned char *row0 = mask;
        const unsigned char *row1 = mask + cols;
        for (c = 0; c < cols; ++c) {
            int sum = 0;
            for (int cc = c - 1; cc <= c + 1; ++cc) {
                if (cc >= 0 && cc < cols) {
                    sum += (int)row0[cc];
                    sum += (int)row1[cc];
                }
            }
            density[c] = sum;
            if (row0[c] != 0u && sum >= 4) {
                ++active;
            }
        }
    }

    /* Bottom row (r = rows - 1). */
    {
        int row_base = (rows - 1) * cols;
        const unsigned char *rowm1 = mask + (rows - 2) * cols;
        const unsigned char *row0 = mask + row_base;
        for (c = 0; c < cols; ++c) {
            int sum = 0;
            for (int cc = c - 1; cc <= c + 1; ++cc) {
                if (cc >= 0 && cc < cols) {
                    sum += (int)rowm1[cc];
                    sum += (int)row0[cc];
                }
            }
            density[row_base + c] = sum;
            if (row0[c] != 0u && sum >= 4) {
                ++active;
            }
        }
    }

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vuint32m1_t vacc = __riscv_vmv_v_x_u32m1(0u, vlmax);
    vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0u, vlmax);

    for (r = 1; r < rows - 1; ++r) {
        int row_base = r * cols;

        /* Left column (c = 0). */
        {
            int sum = 0;
            const unsigned char *rowm1 = mask + (r - 1) * cols;
            const unsigned char *row0 = mask + row_base;
            const unsigned char *rowp1 = mask + (r + 1) * cols;
            sum = (int)rowm1[0] + (int)rowm1[1] + (int)row0[0] + (int)row0[1] + (int)rowp1[0] + (int)rowp1[1];
            density[row_base] = sum;
            if (row0[0] != 0u && sum >= 4) {
                ++active;
            }
        }

        /* Right column (c = cols - 1). */
        {
            int c_last = cols - 1;
            int sum = 0;
            const unsigned char *rowm1 = mask + (r - 1) * cols;
            const unsigned char *row0 = mask + row_base;
            const unsigned char *rowp1 = mask + (r + 1) * cols;
            sum = (int)rowm1[c_last - 1] + (int)rowm1[c_last] + (int)row0[c_last - 1] + (int)row0[c_last] +
                  (int)rowp1[c_last - 1] + (int)rowp1[c_last];
            density[row_base + c_last] = sum;
            if (row0[c_last] != 0u && sum >= 4) {
                ++active;
            }
        }

        const uint8_t *top = (const uint8_t *)(const void *)(mask + (r - 1) * cols);
        const uint8_t *mid = (const uint8_t *)(const void *)(mask + row_base);
        const uint8_t *bot = (const uint8_t *)(const void *)(mask + (r + 1) * cols);
        int32_t *out = (int32_t *)(const void *)(density + row_base);

        c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e8mf4((size_t)((cols - 1) - c));

            vuint8mf4_t t0 = __riscv_vle8_v_u8mf4(top + c - 1, vl);
            vuint8mf4_t t1 = __riscv_vle8_v_u8mf4(top + c, vl);
            vuint8mf4_t t2 = __riscv_vle8_v_u8mf4(top + c + 1, vl);
            vuint8mf4_t m0 = __riscv_vle8_v_u8mf4(mid + c - 1, vl);
            vuint8mf4_t m1 = __riscv_vle8_v_u8mf4(mid + c, vl);
            vuint8mf4_t m2 = __riscv_vle8_v_u8mf4(mid + c + 1, vl);
            vuint8mf4_t b0 = __riscv_vle8_v_u8mf4(bot + c - 1, vl);
            vuint8mf4_t b1 = __riscv_vle8_v_u8mf4(bot + c, vl);
            vuint8mf4_t b2 = __riscv_vle8_v_u8mf4(bot + c + 1, vl);

            vuint32m1_t sum = __riscv_vzext_vf4_u32m1(t0, vl);
            sum = __riscv_vadd_vv_u32m1(sum, __riscv_vzext_vf4_u32m1(t1, vl), vl);
            sum = __riscv_vadd_vv_u32m1(sum, __riscv_vzext_vf4_u32m1(t2, vl), vl);
            sum = __riscv_vadd_vv_u32m1(sum, __riscv_vzext_vf4_u32m1(m0, vl), vl);
            sum = __riscv_vadd_vv_u32m1(sum, __riscv_vzext_vf4_u32m1(m1, vl), vl);
            sum = __riscv_vadd_vv_u32m1(sum, __riscv_vzext_vf4_u32m1(m2, vl), vl);
            sum = __riscv_vadd_vv_u32m1(sum, __riscv_vzext_vf4_u32m1(b0, vl), vl);
            sum = __riscv_vadd_vv_u32m1(sum, __riscv_vzext_vf4_u32m1(b1, vl), vl);
            sum = __riscv_vadd_vv_u32m1(sum, __riscv_vzext_vf4_u32m1(b2, vl), vl);

            __riscv_vse32_v_i32m1(out + c, __riscv_vreinterpret_v_u32m1_i32m1(sum), vl);

            vbool32_t m_mask = __riscv_vmsne_vx_u8mf4_b32(m1, 0, vl);
            vbool32_t m_sum = __riscv_vmsgeu_vx_u32m1_b32(sum, 4u, vl);
            vbool32_t m_act = __riscv_vmand_mm_b32(m_mask, m_sum, vl);
            vuint32m1_t vhit = __riscv_vmerge_vxm_u32m1(vzero, 1u, m_act, vl);
            vacc = __riscv_vadd_vv_u32m1(vacc, vhit, vl);

            c += (int)vl;
        }
    }

    vuint32m1_t vred = __riscv_vredsum_vs_u32m1_u32m1(vacc, vzero, vlmax);
    active += (int)__riscv_vmv_x_s_u32m1_u32(vred);

    return active;
}
