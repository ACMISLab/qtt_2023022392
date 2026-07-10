/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4409
 * Dataset record id: teacher::codenet_aa7e7927a1c06d49_variant_a::grounded_direct_v1
 * sample_id: codenet_aa7e7927a1c06d49_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
 * profile_bucket: vec1d_int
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
int build_sparse_prime_profile(int limit, unsigned char *mark, int *prime_out, int out_cap, long long *profile_sum) {
    int i;
    int write_count = 0;
    int prime_count = 0;
    long long sum = 0;

    if (limit < 2 || mark == 0) {
        if (profile_sum != 0) {
            *profile_sum = 0;
        }
        return 0;
    }

    for (i = 0; i <= limit; ++i) {
        mark[i] = 0;
    }
    mark[0] = 1;
    mark[1] = 1;

    for (i = 2; i <= limit; ++i) {
        if (mark[i] != 0) {
            if ((i & 3) == 0) {
                sum -= (i >> 1);
            }
            continue;
        }

        if (prime_out != 0 && write_count < out_cap) {
            prime_out[write_count] = i;
            ++write_count;
        }
        ++prime_count;
        sum += (long long)i * (long long)((i & 1) ? 2 : 1);

        if ((long long)i * (long long)i > (long long)limit) {
            continue;
        }

        for (int j = i * i; j <= limit; j += i) {
            if (mark[j] == 0) {
                mark[j] = 1;
                if (((j / i) & 1) != 0) {
                    sum -= 1;
                }
            }
        }
    }

    if (profile_sum != 0) {
        *profile_sum = sum;
    }
    return prime_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_sparse_prime_profile(int limit, unsigned char *mark, int *prime_out, int out_cap, long long *profile_sum)
{
    int i;
    int write_count = 0;
    int prime_count = 0;
    long long sum = 0;

    if (limit < 2 || mark == 0) {
        if (profile_sum != 0) {
            *profile_sum = 0;
        }
        return 0;
    }

    int total = limit + 1;
    for (int idx = 0; idx < total;) {
        size_t vl = __riscv_vsetvl_e8m8((size_t)(total - idx));
        vuint8m8_t vzero = __riscv_vmv_v_x_u8m8(0, vl);
        __riscv_vse8_v_u8m8((uint8_t *)(mark + idx), vzero, vl);
        idx += (int)vl;
    }

    mark[0] = 1;
    mark[1] = 1;

    for (i = 2; i <= limit; ++i) {
        if (mark[i] != 0) {
            if ((i & 3) == 0) {
                sum -= (i >> 1);
            }
            continue;
        }

        if (prime_out != 0 && write_count < out_cap) {
            prime_out[write_count] = i;
            ++write_count;
        }
        ++prime_count;
        sum += (long long)i * (long long)((i & 1) ? 2 : 1);

        if ((long long)i * (long long)i > (long long)limit) {
            continue;
        }

        int j = i * i;
        ptrdiff_t byte_stride = (ptrdiff_t)i;
        int chunk_parity = i & 1;
        long long dec = 0;

        while (j <= limit) {
            int remain = (limit - j) / i + 1;
            size_t vl = __riscv_vsetvl_e8m1((size_t)remain);

            vuint8m1_t vmark =
                __riscv_vlse8_v_u8m1((const uint8_t *)(mark + j), byte_stride, vl);
            vbool8_t m_zero = __riscv_vmseq_vx_u8m1_b8(vmark, 0, vl);

            vuint8m1_t vone = __riscv_vmv_v_x_u8m1(1, vl);
            __riscv_vsse8_v_u8m1_m(m_zero, (uint8_t *)(mark + j), byte_stride, vone, vl);

            vuint8m1_t vid = __riscv_vid_v_u8m1(vl);
            vuint8m1_t vid_parity = __riscv_vand_vx_u8m1(vid, 1, vl);
            vbool8_t m_odd = chunk_parity ? __riscv_vmseq_vx_u8m1_b8(vid_parity, 0, vl)
                                          : __riscv_vmsne_vx_u8m1_b8(vid_parity, 0, vl);

            vbool8_t m_dec = __riscv_vmand_mm_b8(m_zero, m_odd, vl);
            dec += (long long)__riscv_vcpop_m_b8(m_dec, vl);

            chunk_parity ^= (int)(vl & 1);
            j += (int)(vl * (size_t)i);
        }

        sum -= dec;
    }

    if (profile_sum != 0) {
        *profile_sum = sum;
    }
    return prime_count;
}
