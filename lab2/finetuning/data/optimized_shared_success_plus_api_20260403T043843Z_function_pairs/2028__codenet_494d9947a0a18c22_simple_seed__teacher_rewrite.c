/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2028
 * Dataset record id: teacher::codenet_494d9947a0a18c22_simple_seed::grounded_direct_v1
 * sample_id: codenet_494d9947a0a18c22_simple_seed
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
void mark_non_primes(_Bool *restrict prime, int MAX) {
    prime[0] = 0;
    prime[1] = 0;
    for (int i = 2; i < MAX; ++i) {
        for (int j = 2 * i; j < MAX; j += i) {
            prime[j] = 0;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_non_primes(_Bool *restrict prime, int MAX)
{
    prime[0] = 0;
    prime[1] = 0;

    if (sizeof(_Bool) != 1) {
        for (int i = 2; i < MAX; ++i) {
            for (int j = 2 * i; j < MAX; j += i) {
                prime[j] = 0;
            }
        }
        return;
    }

    unsigned char *p = (unsigned char *)prime;
    for (int i = 2; i < MAX; ++i) {
        int k_end = (MAX - 1) / i;
        int count = k_end - 1;
        if (count <= 0) {
            continue;
        }

        ptrdiff_t stride = (ptrdiff_t)i;
        unsigned char *base = p + (ptrdiff_t)(2 * i);
        for (int k = 0; k < count;) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)(count - k));
            vuint8m1_t vz = __riscv_vmv_v_x_u8m1(0, vl);
            __riscv_vsse8_v_u8m1(base + (ptrdiff_t)k * stride, stride, vz, vl);
            k += (int)vl;
        }
    }
}
