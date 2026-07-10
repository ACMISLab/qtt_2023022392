/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5703
 * Dataset record id: teacher::codenet_e8bd99b265c60778_simple_seed::grounded_direct_v1
 * sample_id: codenet_e8bd99b265c60778_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
int getNPrimeForProgression(int a, int d, int n, const unsigned char *restrict is_prime) {
    int count = 0;
    int value = a;
    while (count < n) {
        count += is_prime[value] ? 1 : 0;
        value += d;
    }
    return value - d;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int getNPrimeForProgression(int a, int d, int n, const unsigned char *restrict is_prime)
{
    if (n <= 0) {
        return a - d;
    }

    int count = 0;
    int value = a;

    while (count < n) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)32);
        const uint8_t *base = (const uint8_t *)(is_prime + value);
        ptrdiff_t stride = (ptrdiff_t)d;

        vuint8m1_t v = __riscv_vlse8_v_u8m1(base, stride, vl);
        vbool8_t m = __riscv_vmsne_vx_u8m1_b8(v, 0, vl);
        size_t block_sum = __riscv_vcpop_m_b8(m, vl);

        if ((size_t)count + block_sum < (size_t)n) {
            count += (int)block_sum;
            value += (int)((ptrdiff_t)vl * stride);
            continue;
        }

        for (size_t i = 0; i < vl; ++i) {
            if (is_prime[value]) {
                ++count;
                if (count == n) {
                    return value;
                }
            }
            value += d;
        }
    }

    return value - d;
}
