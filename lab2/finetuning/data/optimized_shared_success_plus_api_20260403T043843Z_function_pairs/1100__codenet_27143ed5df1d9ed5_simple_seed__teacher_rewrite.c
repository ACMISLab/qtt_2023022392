/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1100
 * Dataset record id: teacher::codenet_27143ed5df1d9ed5_simple_seed::grounded_direct_v1
 * sample_id: codenet_27143ed5df1d9ed5_simple_seed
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
void mark_composites(int *isprime, int n) {
    int i = 2;
    while (i <= n) {
        if (isprime[i] != 0) {
            int j = 2;
            while (i * j <= n) {
                isprime[i * j] = 0;
                ++j;
            }
        }
        ++i;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_composites(int *isprime, int n)
{
    if (n < 2) {
        return;
    }

    for (int i = 2; i <= n; ++i) {
        if (isprime[i] == 0) {
            continue;
        }

        int j_max = n / i;
        if (j_max < 2) {
            continue;
        }

        int count = j_max - 1;
        ptrdiff_t byte_stride = (ptrdiff_t)i * (ptrdiff_t)sizeof(int32_t);
        int32_t *p = (int32_t *)(isprime + i * 2);

        while (count > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)count);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vsse32_v_i32m1(p, byte_stride, vzero, vl);
            p += (ptrdiff_t)i * (ptrdiff_t)vl;
            count -= (int)vl;
        }
    }
}
