/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1576
 * Dataset record id: teacher::codenet_382dbf580216e3eb_simple_seed::grounded_direct_v1
 * sample_id: codenet_382dbf580216e3eb_simple_seed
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
int mcxi2int(const char *s){
    int x = 0;
    for (int i = 0; s[i] != '\0'; ++i){
        int unit = 0;
        switch (s[i]){
            case 'm': unit = 1000; break;
            case 'c': unit = 100; break;
            case 'x': unit = 10; break;
            case 'i': unit = 1; break;
            default: break;
        }
        x += unit * ((i > 0 && s[i - 1] >= '0' && s[i - 1] <= '9') ? (s[i - 1] - '0') : 1);
    }
    return x;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int mcxi2int(const char *s)
{
    size_t n = 0;
    while (s[n] != '\0') {
        ++n;
    }
    if (n == 0) {
        return 0;
    }

    int32_t prod[n];
    for (size_t i = 0; i < n; ++i) {
        int32_t unit = 0;
        switch (s[i]) {
            case 'm': unit = 1000; break;
            case 'c': unit = 100; break;
            case 'x': unit = 10; break;
            case 'i': unit = 1; break;
            default: unit = 0; break;
        }

        int32_t mul = 1;
        if (i > 0) {
            unsigned char p = (unsigned char)s[i - 1];
            if (p >= (unsigned char)'0' && p <= (unsigned char)'9') {
                mul = (int32_t)(p - (unsigned char)'0');
            }
        }
        prod[i] = unit * mul;
    }

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    size_t i = 0;
    for (; i + vlmax <= n; i += vlmax) {
        vint32m1_t v = __riscv_vle32_v_i32m1(prod + i, vlmax);
        vacc = __riscv_vadd_vv_i32m1(vacc, v, vlmax);
    }

    int x = 0;
    for (; i < n; ++i) {
        x += (int)prod[i];
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vreduced = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int32_t out[1];
    size_t vl1 = __riscv_vsetvl_e32m1(1);
    __riscv_vse32_v_i32m1(out, vreduced, vl1);
    x += (int)out[0];
    return x;
}
