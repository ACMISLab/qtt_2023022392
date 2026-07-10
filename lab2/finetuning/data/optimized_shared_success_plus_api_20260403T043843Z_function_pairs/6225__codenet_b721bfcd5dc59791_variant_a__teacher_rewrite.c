/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6225
 * Dataset record id: teacher::codenet_b721bfcd5dc59791_variant_a::whitelist_strict_v1
 * sample_id: codenet_b721bfcd5dc59791_variant_a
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
int sieve_bucket_update(int limit, int last_limit, unsigned char *is_prime, int *buckets, int bucket_count, int stride) {
    int prime_count = 0;
    int positive_sum = 0;

    if (limit < 2 || is_prime == 0) {
        return 0;
    }
    if (stride < 1) {
        stride = 1;
    }

    for (int i = 2; i <= limit; ++i) {
        if (!is_prime[i]) {
            continue;
        }

        prime_count++;

        int first_mul = (last_limit + i - 1) / i;
        if (first_mul < 2) {
            first_mul = 2;
        }

        for (int j = first_mul * i; j <= limit; j += i) {
            is_prime[j] = 0;

            if (buckets != 0 && bucket_count > 0) {
                int idx = (j / stride) % bucket_count;
                int cur = *(buckets + idx);

                if ((j & 1) == 0) {
                    *(buckets + idx) = cur + 1;
                } else if (cur > 0) {
                    *(buckets + idx) = cur - 1;
                }
            }
        }
    }

    if (buckets != 0 && bucket_count > 0) {
        for (int k = 0; k < bucket_count; k += stride) {
            int v = *(buckets + k);
            if (v > 0) {
                positive_sum += v;
            }
        }
    }

    return prime_count + positive_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sieve_bucket_update(int limit, int last_limit, unsigned char *is_prime, int *buckets, int bucket_count, int stride)
{
    int prime_count = 0;
    int positive_sum = 0;

    if (limit < 2 || is_prime == 0) {
        return 0;
    }
    if (stride < 1) {
        stride = 1;
    }

    for (int i = 2; i <= limit; ++i) {
        if (!is_prime[i]) {
            continue;
        }

        prime_count++;

        int first_mul = (last_limit + i - 1) / i;
        if (first_mul < 2) {
            first_mul = 2;
        }

        for (int j = first_mul * i; j <= limit; j += i) {
            is_prime[j] = 0;

            if (buckets != 0 && bucket_count > 0) {
                int idx = (j / stride) % bucket_count;
                int cur = *(buckets + idx);

                if ((j & 1) == 0) {
                    *(buckets + idx) = cur + 1;
                } else if (cur > 0) {
                    *(buckets + idx) = cur - 1;
                }
            }
        }
    }

    if (buckets != 0 && bucket_count > 0) {
        const int count = (bucket_count + stride - 1) / stride;
        const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);

        const size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
        const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vacc = vzero;

        int t = 0;
        const int32_t *ptr = (const int32_t *)buckets;
        for (; t + (int)vlmax <= count;
             t += (int)vlmax, ptr += (ptrdiff_t)vlmax * (ptrdiff_t)stride) {
            vint32m1_t vb = __riscv_vlse32_v_i32m1(ptr, byte_stride, vlmax);
            vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(vb, 0, vlmax);
            vint32m1_t vpos = __riscv_vmerge_vvm_i32m1(vzero, vb, mpos, vlmax);
            vacc = __riscv_vadd_vv_i32m1(vacc, vpos, vlmax);
        }

        if (t < count) {
            const size_t vl = __riscv_vsetvl_e32m1((size_t)(count - t));
            vint32m1_t vb = __riscv_vlse32_v_i32m1(ptr, byte_stride, vl);
            vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(vb, 0, vl);
            vint32m1_t vpos = __riscv_vmerge_vvm_i32m1(vzero, vb, mpos, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, vpos, vl);
        }

        positive_sum = (int)__riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax));
    }

    return prime_count + positive_sum;
}
