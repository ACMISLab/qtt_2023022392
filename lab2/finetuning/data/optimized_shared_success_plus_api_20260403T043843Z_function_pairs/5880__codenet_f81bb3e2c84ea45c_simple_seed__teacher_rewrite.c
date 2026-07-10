/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5880
 * Dataset record id: teacher::codenet_f81bb3e2c84ea45c_simple_seed::grounded_direct_v1
 * sample_id: codenet_f81bb3e2c84ea45c_simple_seed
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
int sum_remove_values(const int *remove_vals, int h) {
    int res = 0;
    for (int idx = 0; idx < h * 5; ++idx) {
        res += remove_vals[idx];
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sum_remove_values(const int *remove_vals, int h)
{
    int n = h * 5;
    if (n <= 0) {
        return 0;
    }

    const int32_t *p = (const int32_t *)remove_vals;
    size_t nsz = (size_t)n;

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vacc = vzero;

    size_t idx = 0;
    for (; idx + vlmax <= nsz; idx += vlmax) {
        vint32m1_t v = __riscv_vle32_v_i32m1(p + idx, vlmax);
        vacc = __riscv_vadd_vv_i32m1(vacc, v, vlmax);
    }

    size_t rem = nsz - idx;
    if (rem != 0) {
        size_t vl = __riscv_vsetvl_e32m1(rem);
        vint32m1_t vtail = __riscv_vle32_v_i32m1_tu(vzero, p + idx, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vtail, vlmax);
    }

    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    return (int)__riscv_vmv_x_s_i32m1_i32(vsum);
}
