/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0712
 * Dataset record id: teacher::codenet_0ae01eb269b5873c_simple_seed::grounded_direct_v1
 * sample_id: codenet_0ae01eb269b5873c_simple_seed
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
int to_mcxi(int x, char *out) {
    int pos = 0;
    int i;

    if (x <= 0) {
        out[0] = '\0';
        return 0;
    }

    for (i = 1000; i >= 1; i /= 10) {
        int tmp = x / i;
        if (tmp == 0) {
            continue;
        }
        if (tmp != 1) {
            out[pos++] = (char)('0' + tmp);
        }
        switch (i) {
            case 1000: out[pos++] = 'm'; break;
            case 100:  out[pos++] = 'c'; break;
            case 10:   out[pos++] = 'x'; break;
            default:   out[pos++] = 'i'; break;
        }
        x %= i;
    }

    out[pos] = '\0';
    return pos;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int to_mcxi(int x, char *out)
{
    int pos = 0;

    if (x <= 0) {
        out[0] = '\0';
        return 0;
    }

    int d0 = x / 1000;
    x %= 1000;
    int d1 = x / 100;
    x %= 100;
    int d2 = x / 10;
    x %= 10;
    int d3 = x;

    int32_t digits[4];
    int32_t ascii[4];
    digits[0] = (int32_t)d0;
    digits[1] = (int32_t)d1;
    digits[2] = (int32_t)d2;
    digits[3] = (int32_t)d3;

    size_t vl = __riscv_vsetvl_e32m1(4);
    vint32m1_t vdig = __riscv_vle32_v_i32m1(digits, vl);
    vint32m1_t vasc = __riscv_vadd_vx_i32m1(vdig, (int32_t)'0', vl);
    __riscv_vse32_v_i32m1(ascii, vasc, vl);

    if (d0 != 0) {
        if (d0 != 1) out[pos++] = (char)ascii[0];
        out[pos++] = 'm';
    }
    if (d1 != 0) {
        if (d1 != 1) out[pos++] = (char)ascii[1];
        out[pos++] = 'c';
    }
    if (d2 != 0) {
        if (d2 != 1) out[pos++] = (char)ascii[2];
        out[pos++] = 'x';
    }
    if (d3 != 0) {
        if (d3 != 1) out[pos++] = (char)ascii[3];
        out[pos++] = 'i';
    }

    out[pos] = '\0';
    return pos;
}
