/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6188
 * Dataset record id: teacher::codenet_a8d4117823f404bb_simple_seed::whitelist_strict_v1
 * sample_id: codenet_a8d4117823f404bb_simple_seed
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
int decode(const char *s) {
    int res = 0, dig = 1;
    for (int i = 0; s[i] != '\0'; ++i) {
        if (s[i] == 'm') res += dig * 1000;
        if (s[i] == 'c') res += dig * 100;
        if (s[i] == 'x') res += dig * 10;
        if (s[i] == 'i') res += dig;
        dig = (s[i] >= '0' && s[i] <= '9') ? (s[i] - '0') : 1;
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int decode(const char *s)
{
    int res = 0;
    int dig = 1;
    const char *p = s;
    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);

    while (*p != '\0') {
        int32_t contrib[256];
        int cnt = 0;

        while (cnt < 256 && *p != '\0') {
            char c = *p++;
            int add = 0;
            if (c == 'm') add = dig * 1000;
            if (c == 'c') add = dig * 100;
            if (c == 'x') add = dig * 10;
            if (c == 'i') add = dig;
            contrib[cnt++] = (int32_t)add;
            dig = (c >= '0' && c <= '9') ? (c - '0') : 1;
        }

        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
        size_t i = 0;
        while (i < (size_t)cnt) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)cnt - i);
            vint32m1_t v = __riscv_vle32_v_i32m1(contrib + i, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
            i += vl;
        }

        vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vs = __riscv_vredsum_vs_i32m1_i32m1(vacc, z, vlmax);
        int32_t tmp = 0;
        __riscv_vse32_v_i32m1(&tmp, vs, 1);
        res += (int)tmp;
    }

    return res;
}
