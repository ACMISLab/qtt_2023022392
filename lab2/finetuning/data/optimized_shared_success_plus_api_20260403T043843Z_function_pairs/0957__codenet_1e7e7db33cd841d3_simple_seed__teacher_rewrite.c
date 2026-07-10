/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0957
 * Dataset record id: teacher::codenet_1e7e7db33cd841d3_simple_seed::grounded_direct_v1
 * sample_id: codenet_1e7e7db33cd841d3_simple_seed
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
void init_isprime_flags(int *isprime, int n) {
    for (int i = 0; i < n; ++i) {
        isprime[i] = (i >= 2);
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init_isprime_flags(int *isprime, int n)
{
    if (n <= 0) return;

    isprime[0] = 0;
    if (n <= 1) return;

    isprime[1] = 0;
    if (n <= 2) return;

    int *p = isprime + 2;
    int remaining = n - 2;
    while (remaining > 0) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)remaining);
        vint32m4_t vone = __riscv_vmv_v_x_i32m4(1, vl);
        __riscv_vse32_v_i32m4((int32_t *)p, vone, vl);
        p += vl;
        remaining -= (int)vl;
    }
}
