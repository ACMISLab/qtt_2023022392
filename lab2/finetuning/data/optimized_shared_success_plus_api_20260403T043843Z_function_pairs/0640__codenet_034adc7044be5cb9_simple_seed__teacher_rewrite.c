/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0640
 * Dataset record id: teacher::codenet_034adc7044be5cb9_simple_seed::grounded_direct_v1
 * sample_id: codenet_034adc7044be5cb9_simple_seed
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
int ch(const char *restrict s, int L) {
    int t = 0;
    for (int i = L - 1, j = 1; i >= 0; --i, j *= 10) {
        t += (s[i] - '0') * j;
    }
    return t;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int ch(const char *restrict s, int L) {
    if (L <= 0) {
        return 0;
    }

    static const int32_t pow10[10] = {
        1, 10, 100, 1000, 10000, 100000, 1000000, 10000000, 100000000, 1000000000};

    int t = 0;
    int offset = 0;
    int remaining = L;
    while (remaining > 0) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)remaining);
        if (offset + (int)vl > (int)(sizeof(pow10) / sizeof(pow10[0]))) {
            vl = (size_t)((int)(sizeof(pow10) / sizeof(pow10[0])) - offset);
        }

        const int8_t *base = (const int8_t *)(s + remaining - 1);
        vint8m1_t vch = __riscv_vlse8_v_i8m1(base, -1, vl);
        vint8m1_t vdig8 = __riscv_vsub_vx_i8m1(vch, (int8_t)'0', vl);

        size_t vl32 = __riscv_vsetvl_e32m4(vl);
        vint32m4_t vdig32 = __riscv_vsext_vf4_i32m4(vdig8, vl32);
        vint32m4_t vw = __riscv_vle32_v_i32m4(&pow10[offset], vl32);
        vint32m4_t vprod = __riscv_vmul_vv_i32m4(vdig32, vw, vl32);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, 1);
        vint32m1_t vsum = __riscv_vredsum_vs_i32m4_i32m1(vprod, vzero, vl32);
        t += __riscv_vmv_x_s_i32m1_i32(vsum);

        offset += (int)vl;
        remaining -= (int)vl;
        if (offset >= (int)(sizeof(pow10) / sizeof(pow10[0]))) {
            break;
        }
    }

    for (int i = remaining - 1, j = pow10[offset]; i >= 0; --i, j *= 10) {
        t += (s[i] - '0') * j;
    }
    return t;
}
