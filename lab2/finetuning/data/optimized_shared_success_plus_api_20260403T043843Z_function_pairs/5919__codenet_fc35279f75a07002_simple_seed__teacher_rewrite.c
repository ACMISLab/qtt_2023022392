/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5919
 * Dataset record id: teacher::codenet_fc35279f75a07002_simple_seed::grounded_direct_v1
 * sample_id: codenet_fc35279f75a07002_simple_seed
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
char *itomcxi(int z, char *res) {
    int pos = 0;
    int div = 1000;
    for (int i = 3; i >= 0; --i) {
        int d = z / div;
        if (d != 0) {
            if (d != 1) {
                res[pos++] = (char)('0' + d);
            }
            switch (i) {
                case 3: res[pos++] = 'm'; break;
                case 2: res[pos++] = 'c'; break;
                case 1: res[pos++] = 'x'; break;
                default: res[pos++] = 'i'; break;
            }
        }
        z %= div;
        div /= 10;
    }
    res[pos] = '\0';
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
char *itomcxi(int z, char *res)
{
    int d0 = z / 1000;
    z %= 1000;
    int d1 = z / 100;
    z %= 100;
    int d2 = z / 10;
    z %= 10;
    int d3 = z;

    int32_t digits[4];
    digits[0] = (int32_t)d0;
    digits[1] = (int32_t)d1;
    digits[2] = (int32_t)d2;
    digits[3] = (int32_t)d3;

    int32_t digit_chars[4];
    size_t vl = __riscv_vsetvl_e32m1(4);
    vint32m1_t vd = __riscv_vle32_v_i32m1(digits, vl);
    vint32m1_t vc = __riscv_vadd_vx_i32m1(vd, (int32_t)'0', vl);
    __riscv_vse32_v_i32m1(digit_chars, vc, vl);

    int pos = 0;
    if (d0 != 0) {
        if (d0 != 1) res[pos++] = (char)digit_chars[0];
        res[pos++] = 'm';
    }
    if (d1 != 0) {
        if (d1 != 1) res[pos++] = (char)digit_chars[1];
        res[pos++] = 'c';
    }
    if (d2 != 0) {
        if (d2 != 1) res[pos++] = (char)digit_chars[2];
        res[pos++] = 'x';
    }
    if (d3 != 0) {
        if (d3 != 1) res[pos++] = (char)digit_chars[3];
        res[pos++] = 'i';
    }

    res[pos] = '\0';
    return res;
}
