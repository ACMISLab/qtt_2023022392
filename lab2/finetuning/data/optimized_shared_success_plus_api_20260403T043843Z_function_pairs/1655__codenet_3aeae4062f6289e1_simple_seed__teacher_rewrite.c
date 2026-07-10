/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1655
 * Dataset record id: teacher::codenet_3aeae4062f6289e1_simple_seed::grounded_direct_v1
 * sample_id: codenet_3aeae4062f6289e1_simple_seed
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
void sieve(int max_n, unsigned char *restrict is_p) {
    for (int i = 2; i <= max_n; ++i) {
        is_p[i] = 1;
    }
    for (int i = 2; i <= max_n / i; ++i) {
        if (is_p[i]) {
            for (int j = i * i; j <= max_n; j += i) {
                is_p[j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sieve(int max_n, unsigned char *restrict is_p)
{
    if (max_n < 2) {
        return;
    }

    unsigned char *p = is_p + 2;
    unsigned long count = (unsigned long)(max_n - 1);
    while (count) {
        unsigned long vl = (unsigned long)__riscv_vsetvl_e8m8(count);
        vuint8m8_t v = __riscv_vmv_v_x_u8m8(1, (__SIZE_TYPE__)vl);
        __riscv_vse8_v_u8m8(p, v, (__SIZE_TYPE__)vl);
        p += vl;
        count -= vl;
    }

    for (int i = 2; i <= max_n / i; ++i) {
        if (is_p[i]) {
            int j = i * i;
            int remaining = max_n - j;
            if (remaining < 0) {
                continue;
            }

            int reps = remaining / i + 1;
            while (reps > 0) {
                unsigned long vl = (unsigned long)__riscv_vsetvl_e8m1((__SIZE_TYPE__)reps);
                vuint8m1_t vz = __riscv_vmv_v_x_u8m1(0, (__SIZE_TYPE__)vl);
                __riscv_vsse8_v_u8m1(is_p + j, (__PTRDIFF_TYPE__)i, vz, (__SIZE_TYPE__)vl);
                j += (int)vl * i;
                reps -= (int)vl;
            }
        }
    }
}
