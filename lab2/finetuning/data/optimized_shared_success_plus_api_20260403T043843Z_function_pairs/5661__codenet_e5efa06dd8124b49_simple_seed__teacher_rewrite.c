/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5661
 * Dataset record id: teacher::codenet_e5efa06dd8124b49_simple_seed::grounded_direct_v1
 * sample_id: codenet_e5efa06dd8124b49_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: vec1d_fp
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
void prime_select_fp(int a, const float *restrict x, const float *restrict y, float *restrict out, int n)
{
    extern double sqrt(double);

    int is_prime = 1;
    int limit = (int)(sqrt((double)a)) + 1;
    for (int d = 2; d < limit; ++d) {
        is_prime &= (a % d) != 0;
    }

    for (int i = 0; i < n; ++i) {
        float xv = x[i];
        float yv = y[i];
        out[i] = is_prime ? xv : yv;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void prime_select_fp(int a, const float *restrict x, const float *restrict y, float *restrict out, int n)
{
double sqrt(double);

    int is_prime = 1;
    int limit = (int)(sqrt((double)a)) + 1;
    for (int d = 2; d < limit; ++d) {
        is_prime &= (a % d) != 0;
    }

    if (n <= 0) return;

    const float *src = is_prime ? x : y;
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(n - i));
        vfloat32m8_t v = __riscv_vle32_v_f32m8(src + i, vl);
        __riscv_vse32_v_f32m8(out + i, v, vl);
        i += (int)vl;
    }
}
