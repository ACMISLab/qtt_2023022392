/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7045
 * Dataset record id: teacher::codenet_b81aae5df69f326f_simple_seed::grounded_direct_v1
 * sample_id: codenet_b81aae5df69f326f_simple_seed
 * split: val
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
int judge(const int a[restrict 21][21]) {
    const int *restrict p = &a[0][0];
    int has_one = 0;
    for (int i = 0; i < 441; ++i) {
        has_one |= (p[i] == 1);
    }
    return has_one ? 0 : 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int judge(const int a[restrict 21][21])
{
    const int32_t *restrict p = (const int32_t *)(const void *)&a[0][0];
    size_t i = 0;
    const size_t n = 441;

    size_t vlmax = __riscv_vsetvl_e32m1(n);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vbool32_t any = __riscv_vmsne_vx_i32m1_b32(vzero, 0, vlmax);

    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1(n - i);
        vint32m1_t v = __riscv_vle32_v_i32m1(p + i, vl);

        vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(v, 1, vl);
        any = __riscv_vmor_mm_b32(any, meq, vl);

        i += vl;
    }

    int has_one = (__riscv_vcpop_m_b32(any, vlmax) != 0);
    return has_one ? 0 : 1;
}
