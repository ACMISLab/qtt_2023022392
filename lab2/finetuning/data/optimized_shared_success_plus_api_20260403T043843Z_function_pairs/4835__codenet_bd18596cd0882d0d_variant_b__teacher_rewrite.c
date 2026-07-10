/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4835
 * Dataset record id: teacher::codenet_bd18596cd0882d0d_variant_b::grounded_direct_v1
 * sample_id: codenet_bd18596cd0882d0d_variant_b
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
int mark_prime_3x3_sums(const int *matrix, int rows, int cols, int stride, int max_value, unsigned char *prime_mask) {
    if (rows <= 0 || cols <= 0 || stride < cols || max_value < 0) {
        return 0;
    }

    int sieve_limit = max_value * 9;
    for (int r = 0; r < rows; ++r) {
        unsigned char *out_row = prime_mask + r * stride;
        for (int c = 0; c < cols; ++c) {
            out_row[c] = 0;
        }
    }
    if (sieve_limit < 2) {
        return 0;
    }

    unsigned char is_prime[sieve_limit + 1];
    for (int i = 0; i <= sieve_limit; ++i) {
        is_prime[i] = 1;
    }
    is_prime[0] = 0;
    is_prime[1] = 0;

    for (int p = 2; p * p <= sieve_limit; ++p) {
        if (is_prime[p]) {
            for (int k = p * p; k <= sieve_limit; k += p) {
                is_prime[k] = 0;
            }
        }
    }

    int total = 0;
    for (int r = 0; r < rows; ++r) {
        int r0 = (r > 0) ? r - 1 : r;
        int r1 = (r + 1 < rows) ? r + 1 : r;
        unsigned char *out_row = prime_mask + r * stride;
        for (int c = 0; c < cols; ++c) {
            int c0 = (c > 0) ? c - 1 : c;
            int c1 = (c + 1 < cols) ? c + 1 : c;
            int sum = 0;

            for (int rr = r0; rr <= r1; ++rr) {
                const int *in_row = matrix + rr * stride;
                for (int cc = c0; cc <= c1; ++cc) {
                    sum += in_row[cc];
                }
            }

            if (sum >= 2 && sum <= sieve_limit && is_prime[sum]) {
                out_row[c] = 1;
                ++total;
            }
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int mark_prime_3x3_sums(const int *matrix, int rows, int cols, int stride, int max_value, unsigned char *prime_mask)
{
    if (rows <= 0 || cols <= 0 || stride < cols || max_value < 0) {
        return 0;
    }

    int sieve_limit = max_value * 9;
    for (int r = 0; r < rows; ++r) {
        unsigned char *out_row = prime_mask + r * stride;
        for (int c = 0; c < cols; ++c) {
            out_row[c] = 0;
        }
    }
    if (sieve_limit < 2) {
        return 0;
    }

    unsigned char is_prime[sieve_limit + 1];
    for (int i = 0; i <= sieve_limit; ++i) {
        is_prime[i] = 1;
    }
    is_prime[0] = 0;
    is_prime[1] = 0;

    for (int p = 2; p * p <= sieve_limit; ++p) {
        if (is_prime[p]) {
            for (int k = p * p; k <= sieve_limit; k += p) {
                is_prime[k] = 0;
            }
        }
    }

    const uint8_t *prime = (const uint8_t *)is_prime;
    int total_scalar = 0;
    uint32_t total_vec = 0;

    if (cols > 2) {
        const size_t vlmax = __riscv_vsetvl_e32m1((size_t)(cols - 2));
        const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
        const vuint8mf4_t v1_8 = __riscv_vmv_v_x_u8mf4(1u, vlmax);
        const vuint32m1_t v0_32 = __riscv_vmv_v_x_u32m1(0u, vlmax);
        const vuint32m1_t v1_32 = __riscv_vmv_v_x_u32m1(1u, vlmax);
        vuint32m1_t vtotal_acc = v0_32;

        for (int r = 0; r < rows; ++r) {
            const int r0 = (r > 0) ? (r - 1) : r;
            const int r1 = (r + 1 < rows) ? (r + 1) : r;
            unsigned char *out_row = prime_mask + r * stride;

            {
                int sum = 0;
                for (int rr = r0; rr <= r1; ++rr) {
                    const int *in_row = matrix + rr * stride;
                    sum += in_row[0];
                    sum += in_row[1];
                }
                if (sum >= 2 && sum <= sieve_limit && prime[sum]) {
                    out_row[0] = 1;
                    total_scalar += 1;
                }
            }

            const int last_c = cols - 1;
            for (int c = 1; c < last_c; c += (int)vlmax) {
                const size_t remaining = (size_t)(last_c - c);
                const vbool32_t m_act = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vlmax);
                vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

                for (int rr = r0; rr <= r1; ++rr) {
                    const int *base = matrix + rr * stride + c;
                    const vint32m1_t vlm1 =
                        __riscv_vle32_v_i32m1_m(m_act, (const int32_t *)(base - 1), vlmax);
                    const vint32m1_t vl0 = __riscv_vle32_v_i32m1_m(m_act, (const int32_t *)(base + 0), vlmax);
                    const vint32m1_t vlp1 =
                        __riscv_vle32_v_i32m1_m(m_act, (const int32_t *)(base + 1), vlmax);

                    vint32m1_t row_sum = __riscv_vadd_vv_i32m1(vlm1, vl0, vlmax);
                    row_sum = __riscv_vadd_vv_i32m1(row_sum, vlp1, vlmax);
                    vsum = __riscv_vadd_vv_i32m1(vsum, row_sum, vlmax);
                }

                const vbool32_t m_ge2 = __riscv_vmsge_vx_i32m1_b32(vsum, 2, vlmax);
                const vbool32_t m_le = __riscv_vmsle_vx_i32m1_b32(vsum, sieve_limit, vlmax);
                const vbool32_t m_inrange = __riscv_vmand_mm_b32(m_ge2, m_le, vlmax);
                const vbool32_t m_valid = __riscv_vmand_mm_b32(m_act, m_inrange, vlmax);

                const vuint32m1_t idx = __riscv_vreinterpret_v_i32m1_u32m1(vsum);
                const vuint8mf4_t flag = __riscv_vluxei32_v_u8mf4_m(m_valid, prime, idx, vlmax);
                const vbool32_t m_prime =
                    __riscv_vmand_mm_b32(m_valid, __riscv_vmsne_vx_u8mf4_b32(flag, 0, vlmax), vlmax);

                __riscv_vse8_v_u8mf4_m(m_prime, (uint8_t *)(out_row + c), v1_8, vlmax);

                const vuint32m1_t vmark = __riscv_vmerge_vvm_u32m1(v0_32, v1_32, m_prime, vlmax);
                vtotal_acc = __riscv_vadd_vv_u32m1(vtotal_acc, vmark, vlmax);
            }

            {
                const int c = cols - 1;
                int sum = 0;
                for (int rr = r0; rr <= r1; ++rr) {
                    const int *in_row = matrix + rr * stride;
                    sum += in_row[c - 1];
                    sum += in_row[c];
                }
                if (sum >= 2 && sum <= sieve_limit && prime[sum]) {
                    out_row[c] = 1;
                    total_scalar += 1;
                }
            }
        }

        const vuint32m1_t vred = __riscv_vredsum_vs_u32m1_u32m1(vtotal_acc, v0_32, vlmax);
        __riscv_vse32_v_u32m1(&total_vec, vred, 1);
    } else {
        for (int r = 0; r < rows; ++r) {
            const int r0 = (r > 0) ? (r - 1) : r;
            const int r1 = (r + 1 < rows) ? (r + 1) : r;
            unsigned char *out_row = prime_mask + r * stride;

            for (int c = 0; c < cols; ++c) {
                const int c0 = (c > 0) ? (c - 1) : c;
                const int c1 = (c + 1 < cols) ? (c + 1) : c;
                int sum = 0;
                for (int rr = r0; rr <= r1; ++rr) {
                    const int *in_row = matrix + rr * stride;
                    for (int cc = c0; cc <= c1; ++cc) {
                        sum += in_row[cc];
                    }
                }

                if (sum >= 2 && sum <= sieve_limit && prime[sum]) {
                    out_row[c] = 1;
                    total_scalar += 1;
                }
            }
        }
    }

    return (int)total_vec + total_scalar;
}
