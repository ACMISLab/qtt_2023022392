/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4064
 * Dataset record id: teacher::codenet_9c79b72f6708f8d2_simple_seed::grounded_direct_v1
 * sample_id: codenet_9c79b72f6708f8d2_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int solve(const int *X, const int *Y, int S) {
    int maximum = 0;
    for (int i = 0; i < S; ++i) {
        int x = *(X + i);
        int y = *(Y + i);
        int candidate = x + y;
        if (candidate > maximum) {
            maximum = candidate;
        }
    }
    return maximum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve(const int *X, const int *Y, int S)
{
    if (S <= 0) return 0;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)S);
    vint32m1_t v_max = __riscv_vmv_v_x_i32m1(0, vlmax);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);

    int i = 0;
    for (; i + (int)vlmax <= S; i += (int)vlmax) {
        vint32m1_t vx = __riscv_vle32_v_i32m1((const int32_t *)(X + i), vlmax);
        vint32m1_t vy = __riscv_vle32_v_i32m1((const int32_t *)(Y + i), vlmax);
        vint32m1_t vsum = __riscv_vadd_vv_i32m1(vx, vy, vlmax);
        v_max = __riscv_vmax_vv_i32m1(v_max, vsum, vlmax);
    }

    int remaining = S - i;
    if (remaining > 0) {
        vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vlmax);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vx_tmp = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(X + i), vlmax);
        vint32m1_t vy_tmp = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(Y + i), vlmax);
        vint32m1_t vx = __riscv_vmerge_vvm_i32m1(vzero, vx_tmp, m, vlmax);
        vint32m1_t vy = __riscv_vmerge_vvm_i32m1(vzero, vy_tmp, m, vlmax);
        vint32m1_t vsum = __riscv_vadd_vv_i32m1(vx, vy, vlmax);
        v_max = __riscv_vmax_vv_i32m1(v_max, vsum, vlmax);
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t v_red = __riscv_vredmax_vs_i32m1_i32m1(v_max, vzero, vlmax);
    int32_t maximum = __riscv_vmv_x_s_i32m1_i32(v_red);
    return (int)maximum;
}
