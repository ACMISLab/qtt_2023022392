/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4265
 * Dataset record id: teacher::codenet_a40b19a30cde0408_simple_seed::grounded_direct_v1
 * sample_id: codenet_a40b19a30cde0408_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: mat2d_int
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
int judge(const int a[restrict static 21][21]) {
    const int *restrict p = &a[0][0];
    int has_one = 0;
    for (int i = 0; i < 21 * 21; ++i) {
        has_one |= (p[i] == 1);
    }
    return has_one ? 0 : 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int judge(const int a[restrict static 21][21])
{
    const int32_t *restrict p = (const int32_t *)&a[0][0];
    const size_t n = (size_t)(21 * 21);

    const size_t vlmax = __riscv_vsetvl_e32m1(n);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (size_t i = 0; i < n;) {
        const size_t vl = __riscv_vsetvl_e32m1(n - i);
        const vint32m1_t v = __riscv_vle32_v_i32m1(p + i, vl);
        const vbool32_t m = __riscv_vmseq_vx_i32m1_b32(v, 1, vl);
        const vint32m1_t zeros = __riscv_vmv_v_x_i32m1(0, vl);
        const vint32m1_t inc = __riscv_vmerge_vxm_i32m1(zeros, 1, m, vl);
        vacc = __riscv_vadd_vv_i32m1_tu(vacc, vacc, inc, vl);
        i += vl;
    }

    __riscv_vsetvl_e32m1(vlmax);
    const vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    const int ones = __riscv_vmv_x_s_i32m1_i32(red);
    return ones ? 0 : 1;
}
