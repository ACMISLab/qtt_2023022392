/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2745
 * Dataset record id: teacher::codenet_65649be985aa31d4_simple_seed::grounded_direct_v1
 * sample_id: codenet_65649be985aa31d4_simple_seed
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
void mark_composites_step(int *prime, int max_n, int step) {
    int upper = max_n * 2;
    int s = step > 0 ? step : 1;
    prime[0] = 0;
    prime[1] = 0;
    for (int j = s * 2; j <= upper; j += s) {
        int v = prime[j];
        prime[j] = v - v;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_composites_step(int *prime, int max_n, int step)
{
    int upper = max_n * 2;
    int s = step > 0 ? step : 1;

    prime[0] = 0;
    prime[1] = 0;

    int start = s * 2;
    if (start > upper) {
        return;
    }

    int count = (upper - start) / s + 1;

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    if (s == 1) {
        int32_t *p = (int32_t *)(prime + start);
        int remaining = count;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            __riscv_vse32_v_i32m1(p, vzero, vl);
            p += (ptrdiff_t)vl;
            remaining -= (int)vl;
        }
        return;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)s * (ptrdiff_t)sizeof(int);
    int32_t *p = (int32_t *)(prime + start);
    int remaining = count;
    while (remaining > 0) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
        __riscv_vsse32_v_i32m1(p, byte_stride, vzero, vl);
        p += (ptrdiff_t)vl * (ptrdiff_t)s;
        remaining -= (int)vl;
    }
}
