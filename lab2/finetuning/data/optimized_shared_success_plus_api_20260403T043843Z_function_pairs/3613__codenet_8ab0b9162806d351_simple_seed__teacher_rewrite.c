/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3613
 * Dataset record id: teacher::codenet_8ab0b9162806d351_simple_seed::grounded_direct_v1
 * sample_id: codenet_8ab0b9162806d351_simple_seed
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
char *itos(int a, char *restrict s) {
    int len = 0;
    int t = a;
    while (t) {
        ++len;
        t /= 10;
    }
    int i = len;
    while (a) {
        s[--i] = (char)(a % 10 + '0');
        a /= 10;
    }
    s[len] = '\0';
    return s;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
char * itos(int a, char *restrict s)
{
    int len = 0;
    int t = a;
    while (t) {
        ++len;
        t /= 10;
    }

    int8_t digits[16];
    int i = len;
    while (a) {
        digits[--i] = (int8_t)(a % 10);
        a /= 10;
    }

    for (int p = 0; p < len; ) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(len - p));
        vint8m1_t vd = __riscv_vle8_v_i8m1((const int8_t *)(digits + p), vl);
        vint8m1_t vc = __riscv_vadd_vx_i8m1(vd, (int8_t)'0', vl);
        __riscv_vse8_v_i8m1((int8_t *)(s + p), vc, vl);
        p += (int)vl;
    }
    s[len] = '\0';
    return s;
}
