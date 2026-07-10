/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1428
 * Dataset record id: teacher::codenet_336218f0fe653af9_simple_seed::grounded_direct_v1
 * sample_id: codenet_336218f0fe653af9_simple_seed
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
int fromMCXI(const char *s) {
    int res = 0, t = 1;
    for (int i = 0; s[i] != '\0'; ++i) {
        switch (s[i]) {
            case 'm': res += t * 1000; t = 1; break;
            case 'c': res += t * 100; t = 1; break;
            case 'x': res += t * 10; t = 1; break;
            case 'i': res += t; t = 1; break;
            default: t = s[i] - '0'; break;
        }
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int fromMCXI(const char *s)
{
    int n = 0;
    while (s[n] != '\0') {
        ++n;
    }

    if (n <= 0) {
        return 0;
    }

    int32_t contrib[n];
    int t = 1;

    for (int i = 0; i < n; ++i) {
        char c = s[i];
        int32_t val = 0;
        switch (c) {
            case 'm':
                val = (int32_t)(t * 1000);
                t = 1;
                break;
            case 'c':
                val = (int32_t)(t * 100);
                t = 1;
                break;
            case 'x':
                val = (int32_t)(t * 10);
                t = 1;
                break;
            case 'i':
                val = (int32_t)t;
                t = 1;
                break;
            default:
                t = (int)c - '0';
                break;
        }
        contrib[i] = val;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t v = __riscv_vle32_v_i32m1(contrib + i, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
        i += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int32_t sum = __riscv_vmv_x_s_i32m1_i32(red);
    return (int)sum;
}
