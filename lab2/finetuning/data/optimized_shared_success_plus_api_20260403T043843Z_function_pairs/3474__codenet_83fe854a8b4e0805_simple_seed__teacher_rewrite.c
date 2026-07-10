/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3474
 * Dataset record id: teacher::codenet_83fe854a8b4e0805_simple_seed::grounded_direct_v1
 * sample_id: codenet_83fe854a8b4e0805_simple_seed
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
int build_maxi_mini_diff(const int *restrict x, int l) {
    int i;
    int maxi = 0;
    int mini = 0;
    int temp;

    for (i = 1; i <= l; ++i) {
        maxi = maxi * 10 + x[i];
    }
    for (i = l; i >= 1; --i) {
        mini = mini * 10 + x[i];
    }
    temp = maxi - mini;
    return temp;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_maxi_mini_diff(const int *restrict x, int l)
{
    if (l <= 0) {
        return 0;
    }

    int32_t coeff[l];
    int64_t pow_high = 1;
    for (int k = 1; k < l; ++k) {
        pow_high *= 10;
    }

    int64_t pow_low = 1;
    for (int i = 0; i < l; ++i) {
        coeff[i] = (int32_t)(pow_high - pow_low);
        pow_low *= 10;
        pow_high /= 10;
    }

    const int32_t *xp = (const int32_t *)(x + 1);
    const int32_t *cp = (const int32_t *)coeff;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)l);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    int idx = 0;
    while (idx < l) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(l - idx));
        vint32m1_t vx = __riscv_vle32_v_i32m1(xp + idx, vl);
        vint32m1_t vc = __riscv_vle32_v_i32m1(cp + idx, vl);
        vint64m2_t vprod = __riscv_vwmul_vv_i64m2(vx, vc, vl);
        vacc = __riscv_vadd_vv_i64m2(vacc, vprod, vl);
        idx += (int)vl;
    }

    __riscv_vsetvl_e64m2(vlmax);
    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, __riscv_vmv_v_x_i64m1(0, vlmax), vlmax);
    long long acc = __riscv_vmv_x_s_i64m1_i64(vred);
    return (int)acc;
}
