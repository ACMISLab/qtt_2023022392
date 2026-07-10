/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1155
 * Dataset record id: teacher::codenet_28f7c5ca7ba6ece0_simple_seed::grounded_direct_v1
 * sample_id: codenet_28f7c5ca7ba6ece0_simple_seed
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
_Bool check(const int *restrict list, int n, int a) {
    int found = 0;
    for (int i = 0; i < n; ++i) {
        found |= (list[i] == a);
    }
    return (_Bool)(found != 0);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
_Bool check(const int *restrict list, int n, int a)
{
    if (n <= 0) {
        return (_Bool)0;
    }

    const int32_t *p = (const int32_t *)(const void *)list;
    const int32_t target = (int32_t)a;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vfound = vzero;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t v = __riscv_vle32_v_i32m1(p + i, vl);
        vbool32_t match = __riscv_vmseq_vx_i32m1_b32(v, target, vl);
        vfound = __riscv_vor_vv_i32m1(vfound, __riscv_vmerge_vxm_i32m1(vzero, 1, match, vl), vl);

        i += (int)vl;
    }

    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vfound, vzero, vlmax);
    return (_Bool)(__riscv_vmv_x_s_i32m1_i32(vsum) != 0);
}
