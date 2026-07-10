/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1822
 * Dataset record id: teacher::codenet_41879757e135548e_simple_seed::grounded_direct_v1
 * sample_id: codenet_41879757e135548e_simple_seed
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
char *encode_roman_like(int v, char *ret) {
    const char *c = "ixcm";
    int pos = 0;
    int divisor = 1000;
    for (int i = 3; i >= 0; --i) {
        int d = (v / divisor) % 10;
        if (d > 1) ret[pos++] = (char)('0' + d);
        if (d > 0) ret[pos++] = c[i];
        divisor /= 10;
    }
    ret[pos] = '\0';
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
char * encode_roman_like(int v, char *ret)
{
    const char *c = "ixcm";
    int32_t digits[4];
    int32_t digit_chars32[4];

    int divisor = 1000;
    for (int i = 3; i >= 0; --i) {
        digits[i] = (int32_t)((v / divisor) % 10);
        divisor /= 10;
    }

    size_t vl = __riscv_vsetvl_e32m1((size_t)4);
    vint32m1_t vd = __riscv_vle32_v_i32m1(digits, vl);
    vint32m1_t vch = __riscv_vadd_vx_i32m1(vd, (int32_t)'0', vl);
    __riscv_vse32_v_i32m1(digit_chars32, vch, vl);

    int pos = 0;
    for (int i = 3; i >= 0; --i) {
        int d = (int)digits[i];
        if (d > 1) ret[pos++] = (char)digit_chars32[i];
        if (d > 0) ret[pos++] = c[i];
    }
    ret[pos] = '\0';
    return ret;
}
