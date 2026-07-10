/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5769
 * Dataset record id: teacher::codenet_ef1b391a98f0fe35_simple_seed::grounded_direct_v1
 * sample_id: codenet_ef1b391a98f0fe35_simple_seed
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
int parse_mcxi(const char *s)
{
    int r = 0;
    for (int i = 0; s[i] != '\0'; ++i) {
        int a = 1;
        if (s[i] >= '0' && s[i] <= '9') {
            a = s[i] - '0';
            ++i;
        }
        switch (s[i]) {
            case 'm': r += a * 1000; break;
            case 'c': r += a * 100; break;
            case 'x': r += a * 10; break;
            case 'i': r += a; break;
            default: break;
        }
    }
    return r;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int parse_mcxi(const char *s)
{
    int32_t buf[64];
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)(sizeof(buf) / sizeof(buf[0])));
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    size_t buf_count = 0;
    for (int i = 0; s[i] != '\0'; ++i) {
        int a = 1;
        char c = s[i];
        if (c >= '0' && c <= '9') {
            a = (int)(c - '0');
            c = s[++i];
        }

        int contrib = 0;
        switch (c) {
            case 'm': contrib = a * 1000; break;
            case 'c': contrib = a * 100; break;
            case 'x': contrib = a * 10; break;
            case 'i': contrib = a; break;
            default: break;
        }

        buf[buf_count++] = (int32_t)contrib;
        if (buf_count == vlmax) {
            vint32m1_t v = __riscv_vle32_v_i32m1(buf, vlmax);
            vacc = __riscv_vadd_vv_i32m1(vacc, v, vlmax);
            buf_count = 0;
        }
    }

    vint32m1_t vred =
        __riscv_vredsum_vs_i32m1_i32m1(vacc, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
    int r = (int)__riscv_vmv_x_s_i32m1_i32(vred);
    for (size_t j = 0; j < buf_count; ++j) {
        r += (int)buf[j];
    }
    return r;
}
