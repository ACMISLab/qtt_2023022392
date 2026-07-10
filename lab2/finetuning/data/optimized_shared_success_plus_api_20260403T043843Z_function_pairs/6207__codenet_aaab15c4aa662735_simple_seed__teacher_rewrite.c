/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6207
 * Dataset record id: teacher::codenet_aaab15c4aa662735_simple_seed::whitelist_strict_v1
 * sample_id: codenet_aaab15c4aa662735_simple_seed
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
int build_simple_seed(unsigned int x, const char s2[4], char *s) {
    int i;
    int pos = 0;
    unsigned int div = 1000;

    x %= 10000;
    for (i = 3; i >= 0; --i) {
        unsigned int digit = (x / div) % 10;
        if (digit == 1) {
            s[pos++] = s2[i];
        } else if (digit == 0) {
            ;
        } else {
            s[pos++] = (char)('0' + digit);
            s[pos++] = s2[i];
        }
        div /= 10;
    }

    s[pos] = '\0';
    return pos;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_simple_seed(unsigned int x, const char s2[4], char *s)
{
    x %= 10000u;

    unsigned int d3u = (x / 1000u) % 10u;
    unsigned int d2u = (x / 100u) % 10u;
    unsigned int d1u = (x / 10u) % 10u;
    unsigned int d0u = x % 10u;

    int32_t digits32[4];
    digits32[0] = (int32_t)d3u;
    digits32[1] = (int32_t)d2u;
    digits32[2] = (int32_t)d1u;
    digits32[3] = (int32_t)d0u;

    int32_t ascii_digits32[4];
    {
        size_t vl = __riscv_vsetvl_e32m1((size_t)4);
        vint32m1_t vdig = __riscv_vle32_v_i32m1(digits32, vl);
        vint32m1_t vasc = __riscv_vadd_vx_i32m1(vdig, (int32_t)'0', vl);
        __riscv_vse32_v_i32m1(ascii_digits32, vasc, vl);
    }

    int c3 = (d3u == 0u) ? 0 : ((d3u == 1u) ? 1 : 2);
    int c2 = (d2u == 0u) ? 0 : ((d2u == 1u) ? 1 : 2);
    int c1 = (d1u == 0u) ? 0 : ((d1u == 1u) ? 1 : 2);
    int c0 = (d0u == 0u) ? 0 : ((d0u == 1u) ? 1 : 2);

    int32_t counts32[4];
    counts32[0] = (int32_t)c3;
    counts32[1] = (int32_t)c2;
    counts32[2] = (int32_t)c1;
    counts32[3] = (int32_t)c0;

    int pos;
    {
        size_t vl = __riscv_vsetvl_e32m1((size_t)4);
        vint32m1_t vcnt = __riscv_vle32_v_i32m1(counts32, vl);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vcnt, __riscv_vmv_v_x_i32m1(0, vl), vl);
        pos = (int)__riscv_vmv_x_s_i32m1_i32(vred);
    }

    int o3 = 0;
    int o2 = o3 + c3;
    int o1 = o2 + c2;
    int o0 = o1 + c1;

    if (d3u == 1u) {
        s[o3] = s2[3];
    } else if (d3u != 0u) {
        s[o3] = (char)ascii_digits32[0];
        s[o3 + 1] = s2[3];
    }

    if (d2u == 1u) {
        s[o2] = s2[2];
    } else if (d2u != 0u) {
        s[o2] = (char)ascii_digits32[1];
        s[o2 + 1] = s2[2];
    }

    if (d1u == 1u) {
        s[o1] = s2[1];
    } else if (d1u != 0u) {
        s[o1] = (char)ascii_digits32[2];
        s[o1 + 1] = s2[1];
    }

    if (d0u == 1u) {
        s[o0] = s2[0];
    } else if (d0u != 0u) {
        s[o0] = (char)ascii_digits32[3];
        s[o0 + 1] = s2[0];
    }

    s[pos] = '\0';
    return pos;
}
