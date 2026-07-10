/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6788
 * Dataset record id: teacher::codenet_4ceae978bef5f5a9_simple_seed::grounded_direct_v1
 * sample_id: codenet_4ceae978bef5f5a9_simple_seed
 * split: val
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
int judge(const int *restrict state) {
    int any = 0;
    for (int i = 0; i < 21; ++i) {
        any |= (state[i] != 0);
    }
    return any;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int judge(const int *restrict state)
{
    size_t vlmax = __riscv_vsetvl_e32m1(21);
    vint32m1_t vor_acc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < 21; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(21 - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(state + i), vl);
        vor_acc = __riscv_vor_vv_i32m1_tu(vor_acc, vor_acc, v, vl);
        i += (int)vl;
    }

    vlmax = __riscv_vsetvl_e32m1(21);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredor_vs_i32m1_i32m1(vor_acc, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vred) != 0;
}
