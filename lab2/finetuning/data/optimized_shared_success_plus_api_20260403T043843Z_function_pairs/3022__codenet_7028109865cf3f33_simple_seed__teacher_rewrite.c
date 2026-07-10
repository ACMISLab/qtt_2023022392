/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3022
 * Dataset record id: teacher::codenet_7028109865cf3f33_simple_seed::grounded_direct_v1
 * sample_id: codenet_7028109865cf3f33_simple_seed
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
int interior_average(const int *restrict a, int count) {
    int ave = 0;
    for (int i = 1; i < count - 1; ++i) {
        ave += a[i];
    }
    return ave / (count - 2);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int interior_average(const int *restrict a, int count)
{
    int n = count - 2;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)a + 1 + i, vl);
        vsum = __riscv_vadd_vv_i32m1(vsum, v, vl);
        i += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, 1);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
    int ave = (int)__riscv_vmv_x_s_i32m1_i32(vred);
    return ave / n;
}
