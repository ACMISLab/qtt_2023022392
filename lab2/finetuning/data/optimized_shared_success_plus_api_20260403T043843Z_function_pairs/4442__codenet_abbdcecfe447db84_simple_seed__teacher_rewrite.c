/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4442
 * Dataset record id: teacher::codenet_abbdcecfe447db84_simple_seed::grounded_direct_v1
 * sample_id: codenet_abbdcecfe447db84_simple_seed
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
int accumulate_digits_weighted(const int *digits, const int *weights, int n) {
    int ans = 0;
    for (int i = 0; i < n; ++i) {
        ans += digits[i] * weights[i];
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_digits_weighted(const int *digits, const int *weights, int n)
{
    if (n <= 0) {
        return 0;
    }

    const size_t n_sz = (size_t)n;
    const size_t vlmax = __riscv_vsetvl_e32m1(n_sz);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    size_t i = 0;
    vint32m1_t vacc = vzero;
    while (i + vlmax <= n_sz) {
        const vint32m1_t vd = __riscv_vle32_v_i32m1((const int32_t *)(digits + i), vlmax);
        const vint32m1_t vw = __riscv_vle32_v_i32m1((const int32_t *)(weights + i), vlmax);
        const vint32m1_t vp = __riscv_vmul_vv_i32m1(vd, vw, vlmax);
        vacc = __riscv_vadd_vv_i32m1(vacc, vp, vlmax);
        i += vlmax;
    }

    const vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int32_t ans32 = 0;
    __riscv_vse32_v_i32m1(&ans32, vred, 1);
    int ans = (int)ans32;

    for (; i < n_sz; ++i) {
        ans += digits[i] * weights[i];
    }

    return ans;
}
