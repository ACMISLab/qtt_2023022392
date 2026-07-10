/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6949
 * Dataset record id: teacher::codenet_8aa189f4f61871ca_simple_seed::grounded_direct_v1
 * sample_id: codenet_8aa189f4f61871ca_simple_seed
 * split: val
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
void sieve_mark_composites(int *prime, int M) {
    for (int i = 2; i < M; ++i) {
        int active = prime[i] != 0;
        for (int j = 2 * i; j < M; j += i) {
            prime[j] = prime[j] * (1 - active);
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sieve_mark_composites(int *prime, int M)
{
    if (prime == 0 || M <= 2) {
        return;
    }

    const size_t vlmax = __riscv_vsetvlmax_e32m1();

    for (int i = 2; i < M; ++i) {
        if (prime[i] == 0) continue;

        const int start = i + i;
        if (start >= M) continue;

        int count = (M - 1 - start) / i + 1;
        int32_t *p = (int32_t *)(prime + start);
        const ptrdiff_t stride = (ptrdiff_t)i * (ptrdiff_t)sizeof(int32_t);

        while (count > 0) {
            const size_t vl = (count >= (int)vlmax) ? vlmax : __riscv_vsetvl_e32m1((size_t)count);
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vsse32_v_i32m1(p, stride, vz, vl);
            p += (ptrdiff_t)vl * (ptrdiff_t)i;
            count -= (int)vl;
        }
    }
}
