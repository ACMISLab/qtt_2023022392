/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1365
 * Dataset record id: teacher::codenet_3105e06c22676897_simple_seed::grounded_direct_v1
 * sample_id: codenet_3105e06c22676897_simple_seed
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
void sieve_mark_multiples(int *cum, int maxn, int step) {
    for (int j = step + step; j < maxn; j += step) {
        int v = cum[j];
        cum[j] = v - v;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sieve_mark_multiples(int *cum, int maxn, int step)
{
    if (step <= 0 || maxn <= 0) return;

    long long start = (long long)step * 2;
    if (start >= (long long)maxn) return;

    int kmax = (maxn - 1) / step;
    if (kmax < 2) return;

    int count = kmax - 1;
    int32_t *base = (int32_t *)cum + (int)start;
    ptrdiff_t byte_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int);

    for (int i = 0; i < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vsse32_v_i32m1(base + (ptrdiff_t)i * (ptrdiff_t)step, byte_stride, vz, vl);
        i += (int)vl;
    }
}
