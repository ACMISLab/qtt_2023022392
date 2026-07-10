/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4423
 * Dataset record id: teacher::codenet_ab4be6fa01392171_variant_a::grounded_direct_v1
 * sample_id: codenet_ab4be6fa01392171_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int mark_prime_candidates_strided(const long long *values, int count, int stride,
                                  const int *trial_primes, int trial_count,
                                  const unsigned char *small_prime_lut, int lut_size,
                                  unsigned char *is_prime_out) {
    int prime_total = 0;
    if (count <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < count; ++i) {
        long long n = values[i * stride];
        int prime_flag = 1;

        if (n < 2) {
            prime_flag = 0;
        } else if (small_prime_lut != 0 && n < (long long)lut_size) {
            prime_flag = small_prime_lut[(int)n] ? 1 : 0;
        } else {
            for (int j = 0; j < trial_count; ++j) {
                long long p = (long long)trial_primes[j];
                if (p <= 1) {
                    continue;
                }
                if (p > n / p) {
                    break;
                }
                if (n % p == 0) {
                    prime_flag = 0;
                    break;
                }
            }
        }

        is_prime_out[i] = (unsigned char)prime_flag;
        prime_total += prime_flag;
    }

    return prime_total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int mark_prime_candidates_strided(const long long *values, int count, int stride, const int *trial_primes, int trial_count, const unsigned char *small_prime_lut, int lut_size, unsigned char *is_prime_out)
{
    if (count <= 0 || stride <= 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(long long);
    size_t vlmax = __riscv_vsetvl_e64m1((size_t)count);
    vint64m1_t v_count = __riscv_vmv_v_x_i64m1(0, vlmax);

    int i = 0;
    for (; i + (int)vlmax <= count; i += (int)vlmax) {
        const int64_t *base = (const int64_t *)(values + (ptrdiff_t)i * (ptrdiff_t)stride);
        vint64m1_t v_n = __riscv_vlse64_v_i64m1(base, byte_stride, vlmax);

        vbool64_t m_prime = __riscv_vmsge_vx_i64m1_b64(v_n, 2, vlmax);

        for (int j = 0; j < trial_count; ++j) {
            int64_t p = (int64_t)trial_primes[j];
            if (p <= 1) continue;
            int64_t p2 = p * p;

            vbool64_t m_ge = __riscv_vmsge_vx_i64m1_b64(v_n, p2, vlmax);
            vbool64_t m_check = __riscv_vmand_mm_b64(m_prime, m_ge, vlmax);

            vint64m1_t v_rem = __riscv_vrem_vx_i64m1(v_n, p, vlmax);
            vbool64_t m_rem0 = __riscv_vmseq_vx_i64m1_b64(v_rem, 0, vlmax);
            vbool64_t m_comp = __riscv_vmand_mm_b64(m_check, m_rem0, vlmax);

            m_prime = __riscv_vmand_mm_b64(m_prime, __riscv_vmnot_m_b64(m_comp, vlmax), vlmax);
        }

        vuint8mf8_t v_out = __riscv_vmv_v_x_u8mf8(0, vlmax);
        v_out = __riscv_vmerge_vxm_u8mf8(v_out, 1, m_prime, vlmax);
        __riscv_vse8_v_u8mf8(is_prime_out + i, v_out, vlmax);

        vint64m1_t v_flags = __riscv_vmv_v_x_i64m1(0, vlmax);
        v_flags = __riscv_vmerge_vxm_i64m1(v_flags, 1, m_prime, vlmax);
        v_count = __riscv_vadd_vv_i64m1(v_count, v_flags, vlmax);
    }

    int tail_total = 0;
    for (; i < count; ++i) {
        long long n = values[(ptrdiff_t)i * (ptrdiff_t)stride];
        int prime_flag = 1;

        if (n < 2) {
            prime_flag = 0;
        } else if (small_prime_lut != 0 && n < (long long)lut_size) {
            prime_flag = small_prime_lut[(int)n] ? 1 : 0;
        } else {
            for (int j = 0; j < trial_count; ++j) {
                long long p = (long long)trial_primes[j];
                if (p <= 1) {
                    continue;
                }
                if (p > n / p) {
                    break;
                }
                if (n % p == 0) {
                    prime_flag = 0;
                    break;
                }
            }
        }

        is_prime_out[i] = (unsigned char)prime_flag;
        tail_total += prime_flag;
    }

    vint64m1_t v_acc0 = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t v_sum = __riscv_vredsum_vs_i64m1_i64m1(v_count, v_acc0, vlmax);
    int64_t sum_lane[1];
    __riscv_vse64_v_i64m1(sum_lane, v_sum, 1);

    return (int)sum_lane[0] + tail_total;
}
