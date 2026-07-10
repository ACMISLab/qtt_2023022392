/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5651
 * Dataset record id: teacher::codenet_e532b4e0cf56e51b_simple_seed::grounded_direct_v1
 * sample_id: codenet_e532b4e0cf56e51b_simple_seed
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
int sum(const int *restrict v, int n, int num) {
    int res = 0;
    for (int i = 0; i < n; ++i) {
        res += v[i];
    }
    return res - num;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sum(const int *restrict v, int n, int num)
{
    if (n <= 0) {
        return -num;
    }

    size_t len = (size_t)n;
    size_t vlmax = __riscv_vsetvl_e32m1(len);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    size_t i = 0;
    while (i < len) {
        size_t vl = __riscv_vsetvl_e32m1(len - i);
        vint32m1_t vec = __riscv_vle32_v_i32m1((const int32_t *)(v + i), vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vec, vl);
        i += vl;
    }

    __riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int32_t lane0;
    __riscv_vse32_v_i32m1(&lane0, red, (size_t)1);

    return (int)lane0 - num;
}
