/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1329
 * Dataset record id: teacher::codenet_2f77a09bcaea185d_simple_seed::grounded_direct_v1
 * sample_id: codenet_2f77a09bcaea185d_simple_seed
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
char *sieve_mark_odd(char *p, int n) {
    int i = 3;
    int j;
    while (i * i < n) {
        for (j = 3 * i; j < n; j += 2 * i) {
            p[j] = '0';
        }
        do {
            i += 2;
        } while (i < n && p[i] != '1');
    }
    return p;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
char *sieve_mark_odd(char *p, int n)
{
    int i = 3;
    while ((long long)i * (long long)i < (long long)n) {
        int start = 3 * i;
        int step = 2 * i;

        if (start < n) {
            int total = 1 + (int)(((n - 1) - start) / step);
            ptrdiff_t stride = (ptrdiff_t)step;

            int k = 0;
            while (k < total) {
                size_t vl = __riscv_vsetvl_e8m1((size_t)(total - k));
                vuint8m1_t vzero = __riscv_vmv_v_x_u8m1((uint8_t)'0', vl);
                __riscv_vsse8_v_u8m1(
                    (uint8_t *)(p + (ptrdiff_t)start + (ptrdiff_t)k * stride), stride, vzero, vl);
                k += (int)vl;
            }
        }

        do {
            i += 2;
        } while (i < n && p[i] != '1');
    }
    return p;
}
