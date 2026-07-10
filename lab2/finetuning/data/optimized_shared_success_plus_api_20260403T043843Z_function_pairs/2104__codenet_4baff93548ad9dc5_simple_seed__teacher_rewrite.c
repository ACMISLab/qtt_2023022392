/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2104
 * Dataset record id: teacher::codenet_4baff93548ad9dc5_simple_seed::grounded_direct_v1
 * sample_id: codenet_4baff93548ad9dc5_simple_seed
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
int format_with_suffix(int input, const char suffix[4], char *str) {
    int top = 0;
    int i;

    for (i = 3; i >= 0; --i) {
        int digit = input % 10;
        if (digit) {
            str[top++] = suffix[i];
            if (digit != 1) {
                str[top++] = (char)('0' + digit);
            }
        }
        input /= 10;
    }

    i = 0;
    while (i < top / 2) {
        char t = str[i];
        str[i] = str[top - 1 - i];
        str[top - 1 - i] = t;
        ++i;
    }

    str[top] = '\0';
    return top;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int format_with_suffix(int input, const char suffix[4], char *str)
{
    int32_t digits32[4];
    int32_t ascii32[4];
    int32_t counts32[4];

    int tmp = input;
    for (int i = 3; i >= 0; --i) {
        digits32[i] = (int32_t)(tmp % 10);
        tmp /= 10;
    }

    for (size_t idx = 0; idx < 4;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(4 - idx));
        vint32m1_t vdig = __riscv_vle32_v_i32m1(digits32 + idx, vl);
        vint32m1_t vascii = __riscv_vadd_vx_i32m1(vdig, (int32_t)'0', vl);
        __riscv_vse32_v_i32m1(ascii32 + idx, vascii, vl);
        idx += vl;
    }

    for (int i = 0; i < 4; ++i) {
        int32_t d = digits32[i];
        counts32[i] = (d == 0) ? 0 : ((d == 1) ? 1 : 2);
    }

    size_t vl = __riscv_vsetvl_e32m1((size_t)4);
    vint32m1_t vcnt = __riscv_vle32_v_i32m1(counts32, vl);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vcnt, __riscv_vmv_v_x_i32m1(0, vl), vl);
    int top = __riscv_vmv_x_s_i32m1_i32(vsum);
    int pos = top;

    for (int i = 3; i >= 0; --i) {
        int32_t d = digits32[i];
        if (d) {
            str[--pos] = suffix[i];
            if (d != 1) {
                str[--pos] = (char)ascii32[i];
            }
        }
    }

    str[top] = '\0';
    return top;
}
