/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1851
 * Dataset record id: teacher::codenet_4245b0540a163011_simple_seed::grounded_direct_v1
 * sample_id: codenet_4245b0540a163011_simple_seed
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
int digit_diff_sorted(const int *z, int t) {
    int ma = 0;
    int mi = 0;
    int p10 = 1;
    for (int i = 0; i < t; ++i) {
        ma += z[i] * p10;
        mi = mi * 10 + z[i];
        p10 *= 10;
    }
    return ma - mi;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int digit_diff_sorted(const int *z, int t)
{
    if (t <= 0) return 0;

    int32_t weights[t];
    int32_t p10 = 1;
    for (int i = 0; i < t; ++i) {
        weights[i] = p10;
        p10 *= 10;
    }

    for (int i = 0, j = t - 1; i < j; ++i, --j) {
        int32_t low = weights[i];
        int32_t high = weights[j];
        weights[i] = low - high;
        weights[j] = high - low;
    }
    if (t & 1) weights[t / 2] = 0;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)t);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int i = 0;
    while (i < t) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(t - i));
        vint32m1_t vz = __riscv_vle32_v_i32m1((const int32_t *)(z + i), vl);
        vint32m1_t vw = __riscv_vle32_v_i32m1(weights + i, vl);
        vint32m1_t vprod = __riscv_vmul_vv_i32m1(vz, vw, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vprod, vl);
        i += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int32_t sum0 = 0;
    __riscv_vse32_v_i32m1(&sum0, vsum, (size_t)1);
    return (int)sum0;
}
