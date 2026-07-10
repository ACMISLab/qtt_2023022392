/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1048
 * Dataset record id: teacher::codenet_2501aa08b7b0cbfd_simple_seed::grounded_direct_v1
 * sample_id: codenet_2501aa08b7b0cbfd_simple_seed
 * split: train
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
void mark_multiples_simple(int *primes, int limit, int factor) {
    for (int j = factor; j * factor < limit; ++j) {
        int idx = j * factor;
        int cur = primes[idx];
        primes[idx] = cur > 0 ? 0 : cur;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_multiples_simple(int *primes, int limit, int factor)
{
    if (factor <= 0) {
        for (int j = factor; j * factor < limit; ++j) {
            int idx = j * factor;
            int cur = primes[idx];
            primes[idx] = cur > 0 ? 0 : cur;
        }
        return;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)factor * (ptrdiff_t)sizeof(int);
    for (int j = factor; j * factor < limit; ) {
        int idx0 = j * factor;
        int diff = limit - idx0;
        int remaining = (diff + factor - 1) / factor;

        size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
        vint32m1_t v = __riscv_vlse32_v_i32m1((const int32_t *)(primes + idx0), byte_stride, vl);
        vint32m1_t sign = __riscv_vsra_vx_i32m1(v, 31, vl);
        vint32m1_t res = __riscv_vand_vv_i32m1(v, sign, vl);
        __riscv_vsse32_v_i32m1((int32_t *)(primes + idx0), byte_stride, res, vl);

        j += (int)vl;
    }
}
