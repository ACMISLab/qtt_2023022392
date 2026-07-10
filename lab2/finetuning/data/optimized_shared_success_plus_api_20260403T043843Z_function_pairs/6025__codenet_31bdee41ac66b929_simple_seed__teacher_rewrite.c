/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6025
 * Dataset record id: teacher::codenet_31bdee41ac66b929_simple_seed::whitelist_strict_v1
 * sample_id: codenet_31bdee41ac66b929_simple_seed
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
int toint(const char *x) {
    int d = 1;
    int sum = 0;
    for (int i = 0; x[i] != '\0'; ++i) {
        char c = x[i];
        if (c >= '0' && c <= '9') {
            d = c - '0';
        } else {
            int value = 0;
            switch (c) {
                case 'm': value = 1000; break;
                case 'c': value = 100; break;
                case 'x': value = 10; break;
                case 'i': value = 1; break;
                default: value = 0; break;
            }
            sum += d * value;
            d = 1;
        }
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int toint(const char *x)
{
    int d = 1;
    int32_t buf[256];
    int buf_len = 0;

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; x[i] != '\0'; ++i) {
        char c = x[i];
        if (c >= '0' && c <= '9') {
            d = (int)(c - '0');
            continue;
        }

        int value;
        switch (c) {
            case 'm': value = 1000; break;
            case 'c': value = 100; break;
            case 'x': value = 10; break;
            case 'i': value = 1; break;
            default: value = 0; break;
        }

        buf[buf_len++] = (int32_t)(d * value);
        d = 1;

        if (buf_len == (int)(sizeof(buf) / sizeof(buf[0]))) {
            for (int j = 0; j < buf_len; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(buf_len - j));
                vint32m1_t v = __riscv_vle32_v_i32m1(buf + j, vl);
                vacc = __riscv_vadd_vv_i32m1_tu(vacc, vacc, v, vl);
                j += (int)vl;
            }
            buf_len = 0;
        }
    }

    if (buf_len) {
        for (int j = 0; j < buf_len; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(buf_len - j));
            vint32m1_t v = __riscv_vle32_v_i32m1(buf + j, vl);
            vacc = __riscv_vadd_vv_i32m1_tu(vacc, vacc, v, vl);
            j += (int)vl;
        }
    }

    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    return (int)__riscv_vmv_x_s_i32m1_i32(vred);
}
