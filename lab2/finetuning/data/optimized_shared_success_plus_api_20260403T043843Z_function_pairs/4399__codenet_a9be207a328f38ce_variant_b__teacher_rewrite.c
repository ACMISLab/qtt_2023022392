/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4399
 * Dataset record id: teacher::codenet_a9be207a328f38ce_variant_b::grounded_direct_v1
 * sample_id: codenet_a9be207a328f38ce_variant_b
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
void prime_neighborhood_sum(const int *grid, int rows, int cols, int limit, int *out, unsigned char *prime) {
    if (!grid || !out || !prime || rows <= 0 || cols <= 0 || limit < 1) {
        return;
    }

    for (int i = 0; i <= limit; ++i) {
        prime[i] = 1;
    }
    prime[0] = 0;
    prime[1] = 0;

    for (int i = 2; i <= limit; ++i) {
        if (prime[i]) {
            for (int j = 2; j <= limit / i; ++j) {
                prime[i * j] = 0;
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    int v = grid[rr * cols + cc];
                    if (v >= 0 && v <= limit && prime[v]) {
                        sum += v;
                    }
                }
            }
            out[r * cols + c] = sum;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void prime_neighborhood_sum(const int *grid, int rows, int cols, int limit, int *out, unsigned char *prime)
{
    if (!grid || !out || !prime || rows <= 0 || cols <= 0 || limit < 1) {
        return;
    }

    for (int i = 0; i <= limit; ++i) {
        prime[i] = 1;
    }
    prime[0] = 0;
    prime[1] = 0;

    for (int i = 2; i <= limit; ++i) {
        if (prime[i]) {
            for (int j = 2; j <= limit / i; ++j) {
                prime[i * j] = 0;
            }
        }
    }

    int prev_row[cols];
    int curr_row[cols];
    int next_row[cols];

    for (int c = 0; c < cols; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(prev_row + c), vzero, vl);
        c += (int)vl;
    }

    const uint8_t *prime_u8 = (const uint8_t *)prime;

    int *prev_buf = prev_row;
    int *curr_buf = curr_row;
    int *next_buf = next_row;

    {
        const int *src = grid;
        int *dst = curr_buf;
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(src + c), vl);
            vbool32_t m_ge0 = __riscv_vmsge_vx_i32m1_b32(v, 0, vl);
            vbool32_t m_lelim = __riscv_vmsle_vx_i32m1_b32(v, limit, vl);
            vbool32_t m_valid = __riscv_vmand_mm_b32(m_ge0, m_lelim, vl);
            vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t safe = __riscv_vmerge_vvm_i32m1(vzero32, v, m_valid, vl);
            vuint32m1_t idx_u32 = __riscv_vreinterpret_v_i32m1_u32m1(safe);

            size_t vl8 = __riscv_vsetvl_e8mf4(vl);
            (void)vl8;
            vuint8mf4_t vp = __riscv_vluxei32_v_u8mf4(prime_u8, idx_u32, vl);
            vbool32_t m_prime = __riscv_vmsne_vx_u8mf4_b32(vp, 0, vl);

            vl = __riscv_vsetvl_e32m1(vl);
            vbool32_t m_keep = __riscv_vmand_mm_b32(m_valid, m_prime, vl);
            vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vzero32, v, m_keep, vl);
            __riscv_vse32_v_i32m1((int32_t *)(dst + c), vout, vl);
            c += (int)vl;
        }
    }

    if (rows > 1) {
        const int *src = grid + cols;
        int *dst = next_buf;
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(src + c), vl);
            vbool32_t m_ge0 = __riscv_vmsge_vx_i32m1_b32(v, 0, vl);
            vbool32_t m_lelim = __riscv_vmsle_vx_i32m1_b32(v, limit, vl);
            vbool32_t m_valid = __riscv_vmand_mm_b32(m_ge0, m_lelim, vl);
            vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t safe = __riscv_vmerge_vvm_i32m1(vzero32, v, m_valid, vl);
            vuint32m1_t idx_u32 = __riscv_vreinterpret_v_i32m1_u32m1(safe);

            size_t vl8 = __riscv_vsetvl_e8mf4(vl);
            (void)vl8;
            vuint8mf4_t vp = __riscv_vluxei32_v_u8mf4(prime_u8, idx_u32, vl);
            vbool32_t m_prime = __riscv_vmsne_vx_u8mf4_b32(vp, 0, vl);

            vl = __riscv_vsetvl_e32m1(vl);
            vbool32_t m_keep = __riscv_vmand_mm_b32(m_valid, m_prime, vl);
            vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vzero32, v, m_keep, vl);
            __riscv_vse32_v_i32m1((int32_t *)(dst + c), vout, vl);
            c += (int)vl;
        }
    } else {
        for (int c = 0; c < cols; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(next_buf + c), vzero, vl);
            c += (int)vl;
        }
    }

    for (int r = 0; r < rows; ++r) {
        int *out_row = out + r * cols;

        if (cols > 2) {
            int c = 1;
            while (c <= cols - 2) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

                vint32m1_t p0 = __riscv_vle32_v_i32m1(prev_buf + c - 1, vl);
                vint32m1_t p1 = __riscv_vle32_v_i32m1(prev_buf + c, vl);
                vint32m1_t p2 = __riscv_vle32_v_i32m1(prev_buf + c + 1, vl);

                vint32m1_t c0 = __riscv_vle32_v_i32m1(curr_buf + c - 1, vl);
                vint32m1_t c1 = __riscv_vle32_v_i32m1(curr_buf + c, vl);
                vint32m1_t c2 = __riscv_vle32_v_i32m1(curr_buf + c + 1, vl);

                vint32m1_t n0 = __riscv_vle32_v_i32m1(next_buf + c - 1, vl);
                vint32m1_t n1 = __riscv_vle32_v_i32m1(next_buf + c, vl);
                vint32m1_t n2 = __riscv_vle32_v_i32m1(next_buf + c + 1, vl);

                vint32m1_t sum = __riscv_vadd_vv_i32m1(p0, p1, vl);
                sum = __riscv_vadd_vv_i32m1(sum, p2, vl);
                sum = __riscv_vadd_vv_i32m1(sum, c0, vl);
                sum = __riscv_vadd_vv_i32m1(sum, c1, vl);
                sum = __riscv_vadd_vv_i32m1(sum, c2, vl);
                sum = __riscv_vadd_vv_i32m1(sum, n0, vl);
                sum = __riscv_vadd_vv_i32m1(sum, n1, vl);
                sum = __riscv_vadd_vv_i32m1(sum, n2, vl);

                __riscv_vse32_v_i32m1(out_row + c, sum, vl);
                c += (int)vl;
            }
        }

        {
            int sum0 = curr_buf[0];
            if (cols > 1) {
                sum0 += curr_buf[1];
            }
            if (r > 0) {
                sum0 += prev_buf[0];
                if (cols > 1) {
                    sum0 += prev_buf[1];
                }
            }
            if (r + 1 < rows) {
                sum0 += next_buf[0];
                if (cols > 1) {
                    sum0 += next_buf[1];
                }
            }
            out_row[0] = sum0;
        }

        if (cols > 1) {
            int last = cols - 1;
            int sum1 = curr_buf[last - 1] + curr_buf[last];
            if (r > 0) {
                sum1 += prev_buf[last - 1] + prev_buf[last];
            }
            if (r + 1 < rows) {
                sum1 += next_buf[last - 1] + next_buf[last];
            }
            out_row[last] = sum1;
        }

        if (r + 1 < rows) {
            int *tmp = prev_buf;
            prev_buf = curr_buf;
            curr_buf = next_buf;
            next_buf = tmp;

            if (r + 2 < rows) {
                const int *src = grid + (r + 2) * cols;
                int *dst = next_buf;
                int c = 0;
                while (c < cols) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                    vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(src + c), vl);
                    vbool32_t m_ge0 = __riscv_vmsge_vx_i32m1_b32(v, 0, vl);
                    vbool32_t m_lelim = __riscv_vmsle_vx_i32m1_b32(v, limit, vl);
                    vbool32_t m_valid = __riscv_vmand_mm_b32(m_ge0, m_lelim, vl);
                    vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vl);
                    vint32m1_t safe = __riscv_vmerge_vvm_i32m1(vzero32, v, m_valid, vl);
                    vuint32m1_t idx_u32 = __riscv_vreinterpret_v_i32m1_u32m1(safe);

                    size_t vl8 = __riscv_vsetvl_e8mf4(vl);
                    (void)vl8;
                    vuint8mf4_t vp = __riscv_vluxei32_v_u8mf4(prime_u8, idx_u32, vl);
                    vbool32_t m_prime = __riscv_vmsne_vx_u8mf4_b32(vp, 0, vl);

                    vl = __riscv_vsetvl_e32m1(vl);
                    vbool32_t m_keep = __riscv_vmand_mm_b32(m_valid, m_prime, vl);
                    vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vzero32, v, m_keep, vl);
                    __riscv_vse32_v_i32m1((int32_t *)(dst + c), vout, vl);
                    c += (int)vl;
                }
            } else {
                for (int c = 0; c < cols; ) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                    __riscv_vse32_v_i32m1((int32_t *)(next_buf + c), vzero, vl);
                    c += (int)vl;
                }
            }
        }
    }
}
