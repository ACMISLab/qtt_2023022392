/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0658
 * Dataset record id: teacher::codenet_05a6bb80d3d6e990_simple_seed::grounded_direct_v1
 * sample_id: codenet_05a6bb80d3d6e990_simple_seed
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
void sieve_clear_multiples(int n, int *restrict era) {
    era[0] = 0;
    era[1] = 0;
    for (int i = 2; i <= n; ++i) {
        if (era[i]) {
            for (int j = i * 2; j <= n; j += i) {
                era[j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sieve_clear_multiples(int n, int *restrict era)
{
    int32_t *e = (int32_t *)era;

    size_t vl2 = __riscv_vsetvl_e32m1((size_t)2);
    vint32m1_t vzero2 = __riscv_vmv_v_x_i32m1(0, vl2);
    __riscv_vse32_v_i32m1(e, vzero2, vl2);

    for (int i = 2; i <= n; ++i) {
        if (!era[i]) {
            continue;
        }

        int j = i + i;
        if (j > n) {
            continue;
        }

        const ptrdiff_t stride = (ptrdiff_t)i * (ptrdiff_t)sizeof(int32_t);
        int remaining = ((n - j) / i) + 1;

        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vsse32_v_i32m1(e + j, stride, z, vl);
            j += (int)vl * i;
            remaining -= (int)vl;
        }
    }
}
