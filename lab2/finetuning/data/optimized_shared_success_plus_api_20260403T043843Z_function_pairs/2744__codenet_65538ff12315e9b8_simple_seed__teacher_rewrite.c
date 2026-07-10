/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2744
 * Dataset record id: teacher::codenet_65538ff12315e9b8_simple_seed::grounded_direct_v1
 * sample_id: codenet_65538ff12315e9b8_simple_seed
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
int toMCXI(int x, char *res) {
    int i;
    int pos = 0;
    int mul = 1000;
    const char *op = "MCXI";

    for (i = 0; i < 4; ++i) {
        if (x >= mul) {
            int div = x / mul;
            x %= mul;
            if (div != 1) {
                res[pos++] = (char)('0' + div);
            }
            res[pos++] = op[i];
        }
        mul /= 10;
    }

    res[pos] = '\0';
    return pos;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int toMCXI(int x, char *res)
{
    int32_t divs[4] = {0, 0, 0, 0};
    int32_t emit_digit[4] = {0, 0, 0, 0};
    int32_t emit_op[4] = {0, 0, 0, 0};
    int32_t digit_chars[4];
    int32_t len_tmp[4];

    int mul = 1000;
    const char op[4] = {'M', 'C', 'X', 'I'};

    for (int i = 0; i < 4; ++i) {
        if (x >= mul) {
            int div = x / mul;
            x %= mul;
            divs[i] = (int32_t)div;
            emit_op[i] = 1;
            emit_digit[i] = (div != 1) ? 1 : 0;
        }
        mul /= 10;
    }

    size_t idx = 0;
    while (idx < 4) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(4 - idx));

        vint32m1_t vdiv = __riscv_vle32_v_i32m1(divs + idx, vl);
        vint32m1_t vdig = __riscv_vadd_vx_i32m1(vdiv, (int32_t)'0', vl);
        __riscv_vse32_v_i32m1(digit_chars + idx, vdig, vl);

        vint32m1_t ved = __riscv_vle32_v_i32m1(emit_digit + idx, vl);
        vint32m1_t veo = __riscv_vle32_v_i32m1(emit_op + idx, vl);
        vint32m1_t vlen = __riscv_vadd_vv_i32m1(ved, veo, vl);
        __riscv_vse32_v_i32m1(len_tmp + idx, vlen, vl);

        idx += vl;
    }

    size_t vl4 = __riscv_vsetvl_e32m1(4);
    vint32m1_t vlen_all = __riscv_vle32_v_i32m1(len_tmp, vl4);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl4);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vlen_all, vacc, vl4);
    int total = __riscv_vmv_x_s_i32m1_i32(vred);

    char *p = res;
    for (int i = 0; i < 4; ++i) {
        if (emit_op[i]) {
            if (emit_digit[i]) {
                *p++ = (char)digit_chars[i];
            }
            *p++ = op[i];
        }
    }
    *p = '\0';
    return total;
}
