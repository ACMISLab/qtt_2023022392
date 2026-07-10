/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3719
 * Dataset record id: teacher::codenet_8f0a1d333b01129c_variant_a::grounded_direct_v1
 * sample_id: codenet_8f0a1d333b01129c_variant_a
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
int sieve_stride_checksum(int limit, unsigned char *prime_flags, int *stripe_sum, int stripe) {
    if (limit <= 0 || stripe <= 0 || prime_flags == 0 || stripe_sum == 0) {
        return 0;
    }

    for (int i = 0; i < limit; ++i) {
        prime_flags[i] = 1u;
    }
    for (int k = 0; k < stripe; ++k) {
        stripe_sum[k] = 0;
    }

    prime_flags[0] = 0u;
    if (limit > 1) {
        prime_flags[1] = 0u;
    }

    for (int p = 2; (long long)p * (long long)p < limit; ++p) {
        if (prime_flags[p]) {
            for (int j = p * p; j < limit; j += p) {
                prime_flags[j] = 0u;
            }
        }
    }

    int checksum = 0;
    for (int i = 2; i < limit; ++i) {
        int lane = i % stripe;
        if (prime_flags[i]) {
            stripe_sum[lane] += i;
            checksum += stripe_sum[lane];
        } else if (lane == 0 && stripe_sum[0] > 0) {
            stripe_sum[0] -= 1;
        }
    }

    return checksum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sieve_stride_checksum(int limit, unsigned char *prime_flags, int *stripe_sum, int stripe)
{
    if (limit <= 0 || stripe <= 0 || prime_flags == 0 || stripe_sum == 0) {
        return 0;
    }

    for (int i = 0; i < limit; ) {
        size_t vl = __riscv_vsetvl_e8m8((size_t)(limit - i));
        vuint8m8_t vone = __riscv_vmv_v_x_u8m8(1u, vl);
        __riscv_vse8_v_u8m8((uint8_t *)(prime_flags + i), vone, vl);
        i += (int)vl;
    }

    for (int k = 0; k < stripe; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(stripe - k));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(stripe_sum + k), vz, vl);
        k += (int)vl;
    }

    prime_flags[0] = 0u;
    if (limit > 1) {
        prime_flags[1] = 0u;
    }

    for (int p = 2; (long long)p * (long long)p < limit; ++p) {
        if (prime_flags[p]) {
            int j = p * p;
            while (j < limit) {
                const int remaining = limit - j;
                const int count = (remaining + p - 1) / p;
                const size_t vl = __riscv_vsetvl_e32m1((size_t)count);

                const vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                const vuint32m1_t vj = __riscv_vadd_vx_u32m1(
                    __riscv_vmul_vx_u32m1(vid, (uint32_t)p, vl), (uint32_t)j, vl);

                const vuint8mf4_t vz = __riscv_vmv_v_x_u8mf4(0u, vl);
                __riscv_vsuxei32_v_u8mf4((uint8_t *)prime_flags, vj, vz, vl);

                j += p * (int)vl;
            }
        }
    }

    int checksum = 0;
    for (int i = 2; i < limit; ++i) {
        int lane = i % stripe;
        if (prime_flags[i]) {
            stripe_sum[lane] += i;
            checksum += stripe_sum[lane];
        } else if (lane == 0 && stripe_sum[0] > 0) {
            stripe_sum[0] -= 1;
        }
    }

    return checksum;
}
