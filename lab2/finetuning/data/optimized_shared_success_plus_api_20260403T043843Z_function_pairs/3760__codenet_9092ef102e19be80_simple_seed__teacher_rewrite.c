/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3760
 * Dataset record id: teacher::codenet_9092ef102e19be80_simple_seed::grounded_direct_v1
 * sample_id: codenet_9092ef102e19be80_simple_seed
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
void eratos(int n, int *prime) {
    for (int i = 0; i < n; ++i) prime[i] = 1;
    if (n > 0) prime[0] = 0;
    if (n > 1) prime[1] = 0;
    for (int i = 2; i <= n / i; ++i) {
        if (prime[i]) {
            for (int j = i * i; j < n; j += i) {
                prime[j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void eratos(int n, int *prime)
{
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t v1 = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1((int32_t *)(prime + i), v1, vl);
        i += (int)vl;
    }

    if (n > 0) prime[0] = 0;
    if (n > 1) prime[1] = 0;

    for (int i = 2; i <= n / i; ++i) {
        if (prime[i]) {
            int j = i * i;
            ptrdiff_t stride_bytes = (ptrdiff_t)i * (ptrdiff_t)sizeof(int);
            while (j < n) {
                int remaining = n - j;
                size_t count = ((size_t)remaining + (size_t)i - 1u) / (size_t)i;
                size_t vl = __riscv_vsetvl_e32m1(count);
                vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vsse32_v_i32m1((int32_t *)(prime + j), stride_bytes, vz, vl);
                j += (int)(vl * (size_t)i);
            }
        }
    }
}
