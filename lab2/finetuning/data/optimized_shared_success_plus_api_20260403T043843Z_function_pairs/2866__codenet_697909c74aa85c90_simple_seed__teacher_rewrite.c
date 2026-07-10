/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2866
 * Dataset record id: teacher::codenet_697909c74aa85c90_simple_seed::grounded_direct_v1
 * sample_id: codenet_697909c74aa85c90_simple_seed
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
_Bool check(const int *restrict grid) {
    int flag = 1;
    for (int i = 0; i < 441; ++i) {
        flag &= (grid[i] != 1);
    }
    return (_Bool)flag;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
_Bool check(const int *restrict grid)
{
    const int32_t *p = (const int32_t *)grid;
    const size_t n = 441;

    size_t i = 0;
    const size_t vlmax = __riscv_vsetvl_e32m1(n);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1(n - i);
        vint32m1_t v = __riscv_vle32_v_i32m1(p + i, vl);
        vbool32_t m = __riscv_vmseq_vx_i32m1_b32(v, 1, vl);
        const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        const vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        const vint32m1_t flags = __riscv_vmerge_vvm_i32m1(vzero, vone, m, vl);
        vacc = __riscv_vadd_vv_i32m1_tu(vacc, vacc, flags, vl);
        i += vl;
    }

    const vint32m1_t vzero_max = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero_max, vlmax);
    int32_t sum = 0;
    __riscv_vse32_v_i32m1(&sum, red, 1);
    return (_Bool)(sum == 0);
}
