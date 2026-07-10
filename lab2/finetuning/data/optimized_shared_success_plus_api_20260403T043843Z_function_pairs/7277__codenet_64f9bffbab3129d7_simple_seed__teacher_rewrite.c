/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7277
 * Dataset record id: teacher::codenet_64f9bffbab3129d7_simple_seed::grounded_direct_v1
 * sample_id: codenet_64f9bffbab3129d7_simple_seed
 * split: test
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
void intstring(int n, int L, char *restrict s) {
    if (L <= 0) {
        s[0] = '\0';
        return;
    }

    int pow = 1;
    for (int i = 0; i < L - 1; ++i) {
        pow *= 10;
    }

    for (int i = 0; i < L; ++i) {
        s[i] = (char)('0' + n / pow);
        n %= pow;
        pow /= 10;
    }

    s[L] = '\0';
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void intstring(int n, int L, char *restrict s)
{
    if (L <= 0) {
        s[0] = '\0';
        return;
    }

    if (n < 0) {
        int pow = 1;
        for (int i = 0; i < L - 1; ++i) pow *= 10;
        for (int i = 0; i < L; ++i) {
            s[i] = (char)('0' + n / pow);
            n %= pow;
            pow /= 10;
        }
        s[L] = '\0';
        return;
    }

    uint8_t digits[L];
    for (size_t j = 0; j < (size_t)L; ) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)L - j);
        __riscv_vse8_v_u8m1(digits + j, __riscv_vmv_v_x_u8m1(0, vl), vl);
        j += vl;
    }

    uint32_t un = (uint32_t)n;
    for (int bit = 31; bit >= 0; --bit) {
        uint8_t carry = (uint8_t)((un >> (unsigned)bit) & 1u);
        for (size_t j = 0; j < (size_t)L; ) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)L - j);

            vuint8m1_t v = __riscv_vle8_v_u8m1(digits + j, vl);

            vbool8_t ge5 = __riscv_vmsgeu_vx_u8m1_b8(v, 5, vl);
            v = __riscv_vadd_vx_u8m1_m(ge5, v, 3, vl);

            vuint8m1_t carry_out = __riscv_vand_vx_u8m1(__riscv_vsrl_vx_u8m1(v, 3, vl), 1, vl);
            v = __riscv_vand_vx_u8m1(__riscv_vsll_vx_u8m1(v, 1, vl), 0x0f, vl);

            vuint8m1_t carry_in = __riscv_vslide1up_vx_u8m1(carry_out, carry, vl);
            v = __riscv_vor_vv_u8m1(v, carry_in, vl);
            __riscv_vse8_v_u8m1(digits + j, v, vl);

            vuint8m1_t last = __riscv_vslidedown_vx_u8m1(carry_out, vl - 1, vl);
            carry = __riscv_vmv_x_s_u8m1_u8(last);

            j += vl;
        }
    }

    for (int i = 0; i < L; ++i) {
        s[i] = (char)('0' + digits[(size_t)L - 1u - (size_t)i]);
    }
    s[L] = '\0';
}
