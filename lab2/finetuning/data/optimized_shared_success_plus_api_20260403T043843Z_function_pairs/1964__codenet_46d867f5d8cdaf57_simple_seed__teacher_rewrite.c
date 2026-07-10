/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1964
 * Dataset record id: teacher::codenet_46d867f5d8cdaf57_simple_seed::grounded_direct_v1
 * sample_id: codenet_46d867f5d8cdaf57_simple_seed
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
void init_cross(int *cross) {
    for (int i = 0; i < 256; ++i) {
        cross[i] = -1;
    }
    cross[0] = 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init_cross(int *cross)
{
    int32_t *p = (int32_t *)cross;
    const int n = 256;
    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vlmax);

    int i = 0;
    for (; i + (int)vlmax <= n; i += (int)vlmax) {
        __riscv_vse32_v_i32m1(p + i, vneg1, vlmax);
    }

    if (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t v = __riscv_vmv_v_x_i32m1(-1, vl);
        __riscv_vse32_v_i32m1(p + i, v, vl);
    }
    cross[0] = 1;
}
