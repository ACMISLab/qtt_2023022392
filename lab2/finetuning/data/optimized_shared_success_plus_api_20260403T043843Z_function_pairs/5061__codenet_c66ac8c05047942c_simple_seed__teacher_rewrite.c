/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5061
 * Dataset record id: teacher::codenet_c66ac8c05047942c_simple_seed::grounded_direct_v1
 * sample_id: codenet_c66ac8c05047942c_simple_seed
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
int fenwick_prefix_sum(const int *array, int i) {
    int s = 0;
    while (i > 0) {
        s += array[i];
        i -= i & (-i);
    }
    return s;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int fenwick_prefix_sum(const int *array, int i)
{
    if (i <= 0) return 0;

    uint32_t idx[64];
    int count = 0;
    while (i > 0 && count < 64) {
        idx[count++] = (uint32_t)i;
        i -= (i & -i);
    }
    if (count == 0) return 0;

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int pos = 0;
    while (pos < count) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - pos));
        vuint32m1_t vidx = __riscv_vle32_v_u32m1(idx + pos, vl);
        vuint32m1_t voff = __riscv_vsll_vx_u32m1(vidx, 2, vl);
        vint32m1_t v = __riscv_vluxei32_v_i32m1((const int32_t *)array, voff, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
        pos += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int32_t sum = __riscv_vmv_x_s_i32m1_i32(vred);
    return (int)sum;
}
