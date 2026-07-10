/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0810
 * Dataset record id: teacher::codenet_11b6272ef24b6939_simple_seed::grounded_direct_v1
 * sample_id: codenet_11b6272ef24b6939_simple_seed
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
int check(const int *restrict field) {
    int all_zero = 1;
    for (int i = 0; i < 21 * 21; ++i) {
        all_zero &= (field[i] == 0);
    }
    return all_zero;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int check(const int *restrict field)
{
    const int32_t *p = (const int32_t *)field;
    const size_t n = (size_t)(21 * 21);

    size_t i = 0;
    size_t vlmax = __riscv_vsetvl_e32m1(n);
    vint32m1_t acc = __riscv_vmv_v_x_i32m1(0, vlmax);

    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1(n - i);
        vint32m1_t v = __riscv_vle32_v_i32m1(p + i, vl);
        acc = __riscv_vor_vv_i32m1(acc, v, vl);
        i += vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t red = __riscv_vredor_vs_i32m1_i32m1(acc, vzero, vlmax);
    int32_t any = __riscv_vmv_x_s_i32m1_i32(red);
    return any == 0;
}
