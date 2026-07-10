/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1057
 * Dataset record id: teacher::codenet_2563a270d5c0b5ce_simple_seed::grounded_direct_v1
 * sample_id: codenet_2563a270d5c0b5ce_simple_seed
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
_Bool *sieve_flags(_Bool *s, int n) {
    for (int i = 0; i < n; ++i) s[i] = 1;
    if (n > 0) s[0] = 0;
    if (n > 1) s[1] = 0;
    for (int i = 2; i < n; ++i) {
        if (s[i]) {
            for (int j = i << 1; j < n; j += i) s[j] = 0;
        }
    }
    return s;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
_Bool* sieve_flags(_Bool *s, int n)
{
    if (n <= 0) {
        return s;
    }

    unsigned char *sb = (unsigned char *)s;

    size_t i = 0;
    size_t nn = (size_t)n;
    while (i < nn) {
        size_t vl = __riscv_vsetvl_e8m1(nn - i);
        vuint8m1_t vone = __riscv_vmv_v_x_u8m1(1, vl);
        __riscv_vse8_v_u8m1(sb + i, vone, vl);
        i += vl;
    }

    if (n > 0) sb[0] = 0;
    if (n > 1) sb[1] = 0;

    for (int p = 2; p < n; ++p) {
        if (sb[p]) {
            size_t step = (size_t)p;
            size_t j = step + step;
            while (j < nn) {
                size_t rem = (nn - j + step - 1) / step;
                size_t vl = __riscv_vsetvl_e8m1(rem);
                vuint8m1_t vzero = __riscv_vmv_v_x_u8m1(0, vl);
                __riscv_vsse8_v_u8m1(sb + j, (ptrdiff_t)step, vzero, vl);
                j += vl * step;
            }
        }
    }

    return s;
}
