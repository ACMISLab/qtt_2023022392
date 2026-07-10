/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3699
 * Dataset record id: teacher::codenet_8ddcb2f09068e21b_simple_seed::grounded_direct_v1
 * sample_id: codenet_8ddcb2f09068e21b_simple_seed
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
void sieve_mark(int *isprime, int maxn) {
    for (int i = 0; i <= maxn; ++i) {
        isprime[i] = 1;
    }
    if (maxn >= 0) isprime[0] = 0;
    if (maxn >= 1) isprime[1] = 0;

    for (int i = 2; i * i <= maxn; ++i) {
        if (isprime[i]) {
            for (int j = 2 * i; j <= maxn; j += i) {
                isprime[j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sieve_mark(int *isprime, int maxn)
{
    if (maxn < 0) {
        return;
    }

    {
        int i = 0;
        while (i <= maxn) {
            size_t avl = (size_t)((int64_t)maxn + 1 - (int64_t)i);
            size_t vl = __riscv_vsetvl_e32m1(avl);
            vint32m1_t v1 = __riscv_vmv_v_x_i32m1(1, vl);
            __riscv_vse32_v_i32m1(isprime + i, v1, vl);
            i += (int)vl;
        }
    }

    isprime[0] = 0;
    if (maxn >= 1) {
        isprime[1] = 0;
    }

    for (int i = 2; (int64_t)i * (int64_t)i <= (int64_t)maxn; ++i) {
        if (isprime[i]) {
            int64_t step = (int64_t)i;
            ptrdiff_t byte_stride = (ptrdiff_t)(step * (int64_t)sizeof(int));
            int64_t j = step + step;
            while (j <= (int64_t)maxn) {
                int64_t rem = (int64_t)maxn - j;
                size_t avl = (size_t)(rem / step + 1);
                size_t vl = __riscv_vsetvl_e32m1(avl);
                vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vsse32_v_i32m1((int32_t *)(isprime + j), byte_stride, vz, vl);
                j += (int64_t)vl * step;
            }
        }
    }
}
