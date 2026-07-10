/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4242
 * Dataset record id: teacher::codenet_a2f55b6f7bb3ed44_simple_seed::grounded_direct_v1
 * sample_id: codenet_a2f55b6f7bb3ed44_simple_seed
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
void eratos(int *prime, int max) {
    for (int i = 0; i <= max; ++i) {
        prime[i] = 1;
    }
    for (int i = 2; i <= max; ++i) {
        int v = prime[i];
        int is_two = (i == 2);
        int is_odd = i & 1;
        prime[i] = v & (is_two | is_odd);
    }
    if (max >= 0) {
        prime[0] = 0;
    }
    if (max >= 1) {
        prime[1] = 0;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void eratos(int *prime, int max)
{
    if (max < 0) {
        return;
    }

    int n = max + 1;
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1((int32_t *)prime + i, vone, vl);
        i += (int)vl;
    }

    prime[0] = 0;
    if (max >= 1) {
        prime[1] = 0;
    }

    if (max >= 4) {
        int remaining = ((max - 4) >> 1) + 1;
        int32_t *p = (int32_t *)(prime + 4);
        const ptrdiff_t stride = (ptrdiff_t)2 * (ptrdiff_t)sizeof(int32_t);
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vsse32_v_i32m1(p, stride, vzero, vl);
            p += (ptrdiff_t)2 * (ptrdiff_t)vl;
            remaining -= (int)vl;
        }
    }
}
