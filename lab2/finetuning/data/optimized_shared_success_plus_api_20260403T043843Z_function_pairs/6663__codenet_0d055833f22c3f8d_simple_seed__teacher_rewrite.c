/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6663
 * Dataset record id: teacher::codenet_0d055833f22c3f8d_simple_seed::grounded_direct_v1
 * sample_id: codenet_0d055833f22c3f8d_simple_seed
 * split: val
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
void simple_sieve(int N, int *prime) {
    for (int i = 0; i <= N; ++i) {
        prime[i] = 1;
    }
    if (N >= 0) prime[0] = 0;
    if (N >= 1) prime[1] = 0;

    for (int i = 2; i * i <= N; ++i) {
        if (prime[i]) {
            for (int j = i; i * j <= N; ++j) {
                prime[i * j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_sieve(int N, int *prime)
{
    if (N >= 0) {
        int32_t *p32 = (int32_t *)prime;
        size_t total = (size_t)N + 1;
        size_t idx = 0;
        while (idx < total) {
            size_t vl = __riscv_vsetvl_e32m1(total - idx);
            vint32m1_t v1 = __riscv_vmv_v_x_i32m1(1, vl);
            __riscv_vse32_v_i32m1(p32 + idx, v1, vl);
            idx += vl;
        }
        prime[0] = 0;
        if (N >= 1) prime[1] = 0;
    }

    int64_t N64 = (int64_t)N;
    for (int i = 2; (int64_t)i * (int64_t)i <= N64; ++i) {
        if (prime[i]) {
            int64_t start = (int64_t)i * (int64_t)i;
            if (start > N64) continue;

            int64_t count = (N64 - start) / (int64_t)i + 1;
            ptrdiff_t stride = (ptrdiff_t)i * (ptrdiff_t)sizeof(int32_t);
            int32_t *base = (int32_t *)prime + (ptrdiff_t)start;

            while (count > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)count);
                vint32m1_t v0 = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vsse32_v_i32m1(base, stride, v0, vl);
                int64_t adv = (int64_t)vl * (int64_t)i;
                base += (ptrdiff_t)adv;
                count -= (int64_t)vl;
            }
        }
    }
}
