/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0766
 * Dataset record id: teacher::codenet_0f385d9412d2f2c9_simple_seed::grounded_direct_v1
 * sample_id: codenet_0f385d9412d2f2c9_simple_seed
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
void getC(int a, int l, char *restrict c) {
    c[l] = '\0';
    for (int i = l - 1, temp = 1; i >= 0; --i, temp *= 10) {
        c[i] = (char)((a % (temp * 10)) / temp) + '0';
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
#include <riscv_vector.h>

#include <stddef.h>
#include <stdint.h>

void getC(int a, int l, char *restrict c)
{
    c[l] = '\0';
    if (l <= 0) return;

    int x = a;
    uint8_t digits[l];
    for (int i = l - 1; i >= 0; --i) {
        digits[i] = (uint8_t)(x % 10);
        x /= 10;
    }

    size_t i = 0;
    while (i < (size_t)l) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)l - i);
        vuint8m1_t v = __riscv_vle8_v_u8m1(digits + i, vl);
        v = __riscv_vadd_vx_u8m1(v, (uint8_t)'0', vl);
        __riscv_vse8_v_u8m1((uint8_t *)c + i, v, vl);
        i += vl;
    }
}
