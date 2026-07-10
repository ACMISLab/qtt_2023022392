/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5830
 * Dataset record id: teacher::codenet_f469925f3f054932_simple_seed::grounded_direct_v1
 * sample_id: codenet_f469925f3f054932_simple_seed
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
int enumerate_primes(int n, int *prime, int *out) {
    int count = 0;
    for (int i = 0; i <= n; ++i) {
        prime[i] = (i >= 2) ? 1 : 0;
    }
    for (int i = 2; i <= n; ++i) {
        if (prime[i]) {
            out[count++] = i;
            for (int j = i + i; j <= n; j += i) {
                prime[j] = 0;
            }
        }
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int enumerate_primes(int n, int *prime, int *out)
{
    int count = 0;

    if (n < 0) {
        return 0;
    }

    prime[0] = 0;
    if (n >= 1) {
        prime[1] = 0;
    }

    if (n >= 2) {
        int idx = 2;
        while (idx <= n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - idx + 1));
            vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
            __riscv_vse32_v_i32m1((int32_t *)(prime + idx), vone, vl);
            idx += (int)vl;
        }
    }

    for (int i = 2; i <= n; ++i) {
        if (prime[i]) {
            out[count++] = i;
            int64_t j = (int64_t)i + (int64_t)i;
            if (j <= (int64_t)n) {
                ptrdiff_t stride_bytes =
                    (ptrdiff_t)i * (ptrdiff_t)sizeof(int32_t);
                while (j <= (int64_t)n) {
                    size_t remaining =
                        (size_t)(((int64_t)n - j) / (int64_t)i + 1);
                    size_t vl = __riscv_vsetvl_e32m1(remaining);
                    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                    __riscv_vsse32_v_i32m1((int32_t *)(prime + (ptrdiff_t)j),
                                          stride_bytes, vzero, vl);
                    j += (int64_t)vl * (int64_t)i;
                }
            }
        }
    }

    return count;
}
