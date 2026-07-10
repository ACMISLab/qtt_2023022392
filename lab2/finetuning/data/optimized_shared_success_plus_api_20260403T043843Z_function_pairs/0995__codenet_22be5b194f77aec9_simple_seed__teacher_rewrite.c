/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0995
 * Dataset record id: teacher::codenet_22be5b194f77aec9_simple_seed::grounded_direct_v1
 * sample_id: codenet_22be5b194f77aec9_simple_seed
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
int sieve_mark_simple(int *s, int max) {
    int k = 2;
    int j = 0;

    if (max < 2) {
        return 0;
    }

    do {
        if (s[k] != 0) {
            j++;
            for (int i = k * k; i <= max; i += k) {
                s[i] = 0;
            }
        }
        k++;
    } while ((long long)k * k <= max);

    return j;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sieve_mark_simple(int *s, int max)
{
    int k = 2;
    int j = 0;

    if (max < 2) {
        return 0;
    }

    do {
        if (s[k] != 0) {
            j++;
            int start = k * k;
            if (start <= max) {
                ptrdiff_t stride_bytes = (ptrdiff_t)k * (ptrdiff_t)sizeof(int);
                int idx = start;
                while (idx <= max) {
                    int remaining = (max - idx) / k + 1;
                    size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                    vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
                    __riscv_vsse32_v_i32m1((int32_t *)(s + idx), stride_bytes, vz, vl);
                    idx += (int)vl * k;
                }
            }
        }
        k++;
    } while ((long long)k * (long long)k <= (long long)max);

    return j;
}
