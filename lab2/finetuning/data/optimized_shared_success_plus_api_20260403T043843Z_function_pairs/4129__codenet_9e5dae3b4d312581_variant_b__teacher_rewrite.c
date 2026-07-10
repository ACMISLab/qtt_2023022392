/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4129
 * Dataset record id: teacher::codenet_9e5dae3b4d312581_variant_b::grounded_direct_v1
 * sample_id: codenet_9e5dae3b4d312581_variant_b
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
void build_prime_neighborhood_scores(const int *matrix, int rows, int cols, int max_value, unsigned char *is_prime, int *scores) {
    for (int i = 0; i <= max_value; ++i) {
        is_prime[i] = 1;
    }
    if (max_value >= 0) is_prime[0] = 0;
    if (max_value >= 1) is_prime[1] = 0;

    for (int p = 2; (long long)p * p <= max_value; ++p) {
        if (!is_prime[p]) continue;
        for (int multiple = p * p; multiple <= max_value; multiple += p) {
            is_prime[multiple] = 0;
        }
    }

    for (int r = 0; r < rows; ++r) {
        int *dst_row = scores + r * cols;
        for (int c = 0; c < cols; ++c) {
            int acc = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) continue;
                const int *src_row = matrix + rr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) continue;
                    int v = src_row[cc];
                    if (v >= 0 && v <= max_value && is_prime[v]) {
                        acc += v;
                    }
                }
            }
            dst_row[c] = acc;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_prime_neighborhood_scores(const int *matrix, int rows, int cols, int max_value, unsigned char *is_prime, int *scores)
{
    if (max_value < 0) {
        for (int r = 0; r < rows; ++r) {
            int *dst_row = scores + (ptrdiff_t)r * (ptrdiff_t)cols;
            for (int c = 0; c < cols;) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                __riscv_vse32_v_i32m1(dst_row + c, __riscv_vmv_v_x_i32m1(0, vl), vl);
                c += (int)vl;
            }
        }
        return;
    }

    {
        int n = max_value + 1;
        for (int i = 0; i < n;) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)(n - i));
            __riscv_vse8_v_u8m1((uint8_t *)is_prime + i, __riscv_vmv_v_x_u8m1(1u, vl), vl);
            i += (int)vl;
        }
    }
    is_prime[0] = 0;
    if (max_value >= 1) is_prime[1] = 0;

    for (int p = 2; (long long)p * p <= max_value; ++p) {
        if (!is_prime[p]) continue;
        for (int multiple = p * p; multiple <= max_value; multiple += p) {
            is_prime[multiple] = 0;
        }
    }

    const uint32_t max_u = (uint32_t)max_value;

    for (int r = 0; r < rows; ++r) {
        int *dst_row = scores + (ptrdiff_t)r * (ptrdiff_t)cols;

        if (rows <= 2 || cols <= 2 || r == 0 || r == rows - 1) {
            for (int c = 0; c < cols; ++c) {
                int acc = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    if (rr < 0 || rr >= rows) continue;
                    const int *src_row = matrix + (ptrdiff_t)rr * (ptrdiff_t)cols;
                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = c + dc;
                        if (cc < 0 || cc >= cols) continue;
                        int v = src_row[cc];
                        if (v >= 0 && v <= max_value && is_prime[v]) {
                            acc += v;
                        }
                    }
                }
                dst_row[c] = acc;
            }
            continue;
        }

        {
            int c = 0;
            int acc = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                const int *src_row = matrix + (ptrdiff_t)rr * (ptrdiff_t)cols;
                for (int dc = 0; dc <= 1; ++dc) {
                    int v = src_row[c + dc];
                    if (v >= 0 && v <= max_value && is_prime[v]) {
                        acc += v;
                    }
                }
            }
            dst_row[c] = acc;
        }

        {
            const uint8_t *prime_base = (const uint8_t *)is_prime;
            const uint32_t *row_m1 = (const uint32_t *)(matrix + (ptrdiff_t)(r - 1) * (ptrdiff_t)cols);
            const uint32_t *row_0 = (const uint32_t *)(matrix + (ptrdiff_t)r * (ptrdiff_t)cols);
            const uint32_t *row_p1 = (const uint32_t *)(matrix + (ptrdiff_t)(r + 1) * (ptrdiff_t)cols);

            int c = 1;
            while (c < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m4((size_t)(cols - 1 - c));

                vuint32m4_t v0 = __riscv_vle32_v_u32m4(row_m1 + c - 1, vl);
                vuint32m4_t v1 = __riscv_vle32_v_u32m4(row_m1 + c, vl);
                vuint32m4_t v2 = __riscv_vle32_v_u32m4(row_m1 + c + 1, vl);
                vuint32m4_t v3 = __riscv_vle32_v_u32m4(row_0 + c - 1, vl);
                vuint32m4_t v4 = __riscv_vle32_v_u32m4(row_0 + c, vl);
                vuint32m4_t v5 = __riscv_vle32_v_u32m4(row_0 + c + 1, vl);
                vuint32m4_t v6 = __riscv_vle32_v_u32m4(row_p1 + c - 1, vl);
                vuint32m4_t v7 = __riscv_vle32_v_u32m4(row_p1 + c, vl);
                vuint32m4_t v8 = __riscv_vle32_v_u32m4(row_p1 + c + 1, vl);

                vuint32m4_t acc = __riscv_vmv_v_x_u32m4(0u, vl);
                vuint8m1_t z8 = __riscv_vmv_v_x_u8m1(0u, vl);

                vbool8_t m;
                vuint8m1_t f;

                m = __riscv_vmsleu_vx_u32m4_b8(v0, max_u, vl);
                f = __riscv_vluxei32_v_u8m1_mu(m, z8, prime_base, v0, vl);
                acc = __riscv_vadd_vv_u32m4_mu(__riscv_vmsne_vx_u8m1_b8(f, 0u, vl), acc, acc, v0, vl);

                m = __riscv_vmsleu_vx_u32m4_b8(v1, max_u, vl);
                f = __riscv_vluxei32_v_u8m1_mu(m, z8, prime_base, v1, vl);
                acc = __riscv_vadd_vv_u32m4_mu(__riscv_vmsne_vx_u8m1_b8(f, 0u, vl), acc, acc, v1, vl);

                m = __riscv_vmsleu_vx_u32m4_b8(v2, max_u, vl);
                f = __riscv_vluxei32_v_u8m1_mu(m, z8, prime_base, v2, vl);
                acc = __riscv_vadd_vv_u32m4_mu(__riscv_vmsne_vx_u8m1_b8(f, 0u, vl), acc, acc, v2, vl);

                m = __riscv_vmsleu_vx_u32m4_b8(v3, max_u, vl);
                f = __riscv_vluxei32_v_u8m1_mu(m, z8, prime_base, v3, vl);
                acc = __riscv_vadd_vv_u32m4_mu(__riscv_vmsne_vx_u8m1_b8(f, 0u, vl), acc, acc, v3, vl);

                m = __riscv_vmsleu_vx_u32m4_b8(v4, max_u, vl);
                f = __riscv_vluxei32_v_u8m1_mu(m, z8, prime_base, v4, vl);
                acc = __riscv_vadd_vv_u32m4_mu(__riscv_vmsne_vx_u8m1_b8(f, 0u, vl), acc, acc, v4, vl);

                m = __riscv_vmsleu_vx_u32m4_b8(v5, max_u, vl);
                f = __riscv_vluxei32_v_u8m1_mu(m, z8, prime_base, v5, vl);
                acc = __riscv_vadd_vv_u32m4_mu(__riscv_vmsne_vx_u8m1_b8(f, 0u, vl), acc, acc, v5, vl);

                m = __riscv_vmsleu_vx_u32m4_b8(v6, max_u, vl);
                f = __riscv_vluxei32_v_u8m1_mu(m, z8, prime_base, v6, vl);
                acc = __riscv_vadd_vv_u32m4_mu(__riscv_vmsne_vx_u8m1_b8(f, 0u, vl), acc, acc, v6, vl);

                m = __riscv_vmsleu_vx_u32m4_b8(v7, max_u, vl);
                f = __riscv_vluxei32_v_u8m1_mu(m, z8, prime_base, v7, vl);
                acc = __riscv_vadd_vv_u32m4_mu(__riscv_vmsne_vx_u8m1_b8(f, 0u, vl), acc, acc, v7, vl);

                m = __riscv_vmsleu_vx_u32m4_b8(v8, max_u, vl);
                f = __riscv_vluxei32_v_u8m1_mu(m, z8, prime_base, v8, vl);
                acc = __riscv_vadd_vv_u32m4_mu(__riscv_vmsne_vx_u8m1_b8(f, 0u, vl), acc, acc, v8, vl);

                __riscv_vse32_v_u32m4((uint32_t *)(dst_row + c), acc, vl);
                c += (int)vl;
            }
        }

        {
            int c = cols - 1;
            int acc = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                const int *src_row = matrix + (ptrdiff_t)rr * (ptrdiff_t)cols;
                for (int dc = -1; dc <= 0; ++dc) {
                    int v = src_row[c + dc];
                    if (v >= 0 && v <= max_value && is_prime[v]) {
                        acc += v;
                    }
                }
            }
            dst_row[c] = acc;
        }
    }
}
