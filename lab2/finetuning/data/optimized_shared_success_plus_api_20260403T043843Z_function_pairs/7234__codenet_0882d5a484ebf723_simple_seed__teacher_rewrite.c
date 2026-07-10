/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7234
 * Dataset record id: teacher::codenet_0882d5a484ebf723_simple_seed::grounded_direct_v1
 * sample_id: codenet_0882d5a484ebf723_simple_seed
 * split: test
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
void mark_primes_simple(int M, int *restrict isPrime) {
    for (int i = 2; i <= M; ++i) {
        isPrime[i] = 1;
    }
    for (int i = 2; i * i <= M; ++i) {
        for (int j = isPrime[i] ? (i + i) : (M + 1); j <= M; j += i) {
            isPrime[j] = 0;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_primes_simple(int M, int *restrict isPrime)
{
    if (M < 2) {
        return;
    }

    int i = 2;
    while (i <= M) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(M - i + 1));
        vint32m1_t v1 = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1((int32_t *)(isPrime + i), v1, vl);
        i += (int)vl;
    }

    for (int p = 2; (int64_t)p * (int64_t)p <= (int64_t)M; ++p) {
        if (isPrime[p]) {
            int j = p + p;
            if (j > M) continue;

            size_t count = (size_t)((M - j) / p + 1);
            ptrdiff_t stride = (ptrdiff_t)p * (ptrdiff_t)sizeof(int);

            while (count) {
                size_t vl = __riscv_vsetvl_e32m1(count);
                vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vsse32_v_i32m1((int32_t *)(isPrime + j), stride, vz, vl);
                j += (int)vl * p;
                count -= vl;
            }
        }
    }
}
