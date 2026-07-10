/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5826
 * Dataset record id: teacher::codenet_f3f30b8a069cad70_simple_seed::grounded_direct_v1
 * sample_id: codenet_f3f30b8a069cad70_simple_seed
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
int to_mcxi(int n, char *out) {
    int pos = 0;
    int div = 1000;
    for (int i = 0; i < 4; ++i) {
        int digit = n / div;
        if (digit > 0) {
            if (digit > 1) {
                out[pos] = (char)('0' + digit);
                ++pos;
            }
            out[pos] = (i == 0) ? 'm' : (i == 1) ? 'c' : (i == 2) ? 'x' : 'i';
            ++pos;
        }
        n -= digit * div;
        div /= 10;
    }
    out[pos] = '\0';
    return pos;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int to_mcxi(int n, char *out) {
    int pos = 0;

    if (n <= 0) {
        out[0] = '\0';
        return 0;
    }

    int div0 = 1000;
    int digit0 = n / div0;
    n -= digit0 * div0;

    int div1 = 100;
    int digit1 = n / div1;
    n -= digit1 * div1;

    int div2 = 10;
    int digit2 = n / div2;
    n -= digit2 * div2;

    int digit3 = n;

    int32_t digits32[4];
    digits32[0] = (int32_t)digit0;
    digits32[1] = (int32_t)digit1;
    digits32[2] = (int32_t)digit2;
    digits32[3] = (int32_t)digit3;

    int32_t digit_chars32[4];

    size_t vl = __riscv_vsetvl_e32m1((size_t)4);
    vint32m1_t vd = __riscv_vle32_v_i32m1(digits32, vl);
    vint32m1_t vc = __riscv_vadd_vx_i32m1(vd, (int32_t)'0', vl);
    __riscv_vse32_v_i32m1(digit_chars32, vc, vl);

    if (digit0 > 0) {
        if (digit0 > 1) out[pos++] = (char)digit_chars32[0];
        out[pos++] = 'm';
    }
    if (digit1 > 0) {
        if (digit1 > 1) out[pos++] = (char)digit_chars32[1];
        out[pos++] = 'c';
    }
    if (digit2 > 0) {
        if (digit2 > 1) out[pos++] = (char)digit_chars32[2];
        out[pos++] = 'x';
    }
    if (digit3 > 0) {
        if (digit3 > 1) out[pos++] = (char)digit_chars32[3];
        out[pos++] = 'i';
    }

    out[pos] = '\0';
    return pos;
}
