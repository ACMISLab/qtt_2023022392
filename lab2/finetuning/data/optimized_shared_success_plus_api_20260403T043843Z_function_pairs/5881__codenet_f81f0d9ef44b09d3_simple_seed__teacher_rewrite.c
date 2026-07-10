/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5881
 * Dataset record id: teacher::codenet_f81f0d9ef44b09d3_simple_seed::grounded_direct_v1
 * sample_id: codenet_f81f0d9ef44b09d3_simple_seed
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
void sieve_mark_composites(int *prime, int max) {
    for (int i = 2; i * i <= max; ++i) {
        if (prime[i] != 0) {
            for (int j = i * i; j <= max; j += i) {
                prime[j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sieve_mark_composites(int *prime, int max)
{
    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 2; i * i <= max; ++i) {
        if (prime[i] != 0) {
            int j = i * i;
            const ptrdiff_t stride_bytes = (ptrdiff_t)i * (ptrdiff_t)sizeof(int32_t);
            while (j <= max) {
                int remaining = (max - j) / i + 1;
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                __riscv_vsse32_v_i32m1((int32_t *)(prime + j), stride_bytes, vz, vl);
                j += (int)vl * i;
            }
        }
    }
}
