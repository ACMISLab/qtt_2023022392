/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6898
 * Dataset record id: teacher::codenet_7cf18ae56a18b572_simple_seed::grounded_direct_v1
 * sample_id: codenet_7cf18ae56a18b572_simple_seed
 * split: val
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
void sieve_flags_simple(char *p, int n) {
    int i;
    int j;
    for (i = 0; i < n; ++i) {
        p[i] = (i == 2 || (i > 2 && (i & 1))) ? '1' : '0';
    }
    for (i = 3; i * i < n; i += 2) {
        if (p[i] == '1') {
            for (j = 3 * i; j < n; j += 2 * i) {
                p[j] = '0';
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sieve_flags_simple(char *p, int n)
{
    if (n <= 0) {
        return;
    }

    int t = 0;
    while (t < n) {
        size_t vl = __riscv_vsetvl_e8m8((size_t)(n - t));
        vint8m8_t vone = __riscv_vmv_v_x_i8m8((int8_t)'1', vl);
        __riscv_vse8_v_i8m8((int8_t *)(p + t), vone, vl);
        t += (int)vl;
    }

    if (n > 0)
        p[0] = '0';
    if (n > 1)
        p[1] = '0';

    {
        int even_count = (n + 1) >> 1;
        char *dst = p;
        ptrdiff_t stride = (ptrdiff_t)2;
        while (even_count > 0) {
            size_t vl = __riscv_vsetvl_e8m8((size_t)even_count);
            vint8m8_t vzero = __riscv_vmv_v_x_i8m8((int8_t)'0', vl);
            __riscv_vsse8_v_i8m8((int8_t *)dst, stride, vzero, vl);
            dst += (ptrdiff_t)vl * stride;
            even_count -= (int)vl;
        }
    }

    if (n > 2)
        p[2] = '1';

    for (int i = 3; (long long)i * (long long)i < (long long)n; i += 2) {
        if (p[i] == '1') {
            int step = i << 1;
            int j = 3 * i;
            if (j >= n) {
                continue;
            }

            int count = (n - 1 - j) / step + 1;
            char *dst = p + j;
            ptrdiff_t stride = (ptrdiff_t)step;
            while (count > 0) {
                size_t vl = __riscv_vsetvl_e8m8((size_t)count);
                vint8m8_t vzero = __riscv_vmv_v_x_i8m8((int8_t)'0', vl);
                __riscv_vsse8_v_i8m8((int8_t *)dst, stride, vzero, vl);
                dst += (ptrdiff_t)vl * stride;
                count -= (int)vl;
            }
        }
    }
}
