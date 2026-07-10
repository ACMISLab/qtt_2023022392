/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1265
 * Dataset record id: teacher::codenet_2d4fcbe717244102_simple_seed::grounded_direct_v1
 * sample_id: codenet_2d4fcbe717244102_simple_seed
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
void mark_composites_from_three(int *restrict prime, int max) {
    for (int i = 3; i * i <= max; ++i) {
        int active = (prime[i] != 0);
        int start = i * i;
        for (int j = start; j <= max; j += i) {
            prime[j] = active ? 0 : prime[j];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_composites_from_three(int *restrict prime, int max)
{
    for (int i = 3; (long long)i * (long long)i <= (long long)max; ++i) {
        if (prime[i] == 0) {
            continue;
        }
        int start = i * i;
        int count = (max - start) / i + 1;
        size_t remaining = (size_t)count;

        ptrdiff_t stride = (ptrdiff_t)i * (ptrdiff_t)sizeof(int32_t);
        int32_t *base = (int32_t *)prime + start;

        size_t vlmax = __riscv_vsetvl_e32m1(remaining);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

        while (remaining) {
            size_t vl = __riscv_vsetvl_e32m1(remaining);
            __riscv_vsse32_v_i32m1(base, stride, vzero, vl);
            base += (ptrdiff_t)vl * (ptrdiff_t)i;
            remaining -= vl;
        }
    }
}
