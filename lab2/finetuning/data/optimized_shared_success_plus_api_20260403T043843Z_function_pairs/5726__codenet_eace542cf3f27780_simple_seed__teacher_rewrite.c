/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5726
 * Dataset record id: teacher::codenet_eace542cf3f27780_simple_seed::grounded_direct_v1
 * sample_id: codenet_eace542cf3f27780_simple_seed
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
int Restore(const int *restrict d, int L) {
    int ret = 0;
    for (int i = L - 1; i >= 0; --i) {
        ret = ret * 10 + d[i];
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int Restore(const int *restrict d, int L)
{
    if (L <= 0) return 0;

    int32_t pow10[/*VLA*/ (size_t)L];
    pow10[0] = 1;
    for (int i = 1; i < L; ++i) {
        pow10[i] = (int32_t)(pow10[i - 1] * 10);
    }

    size_t vl_acc = __riscv_vsetvl_e32m1((size_t)L);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vl_acc);

    int i = 0;
    while (i < L) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(L - i));
        vint32m1_t vd = __riscv_vle32_v_i32m1((const int32_t *)(d + i), vl);
        vint32m1_t vp = __riscv_vle32_v_i32m1((const int32_t *)(pow10 + i), vl);
        vint64m2_t vprod = __riscv_vwmul_vv_i64m2(vd, vp, vl);
        vacc = __riscv_vadd_vv_i64m2_tu(vacc, vacc, vprod, vl);
        i += (int)vl;
    }

    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vl_acc);
    return (int)__riscv_vmv_x_s_i64m1_i64(vred);
}
