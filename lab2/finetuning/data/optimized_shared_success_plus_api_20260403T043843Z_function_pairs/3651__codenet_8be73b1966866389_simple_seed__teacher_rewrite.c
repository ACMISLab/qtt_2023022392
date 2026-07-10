/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3651
 * Dataset record id: teacher::codenet_8be73b1966866389_simple_seed::grounded_direct_v1
 * sample_id: codenet_8be73b1966866389_simple_seed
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
int reset_vis_and_count_prefix(int value, int n, int *vis, const int *pre, int pre_size)
{
    int i = 0;
    int count = pre_size > 0 ? pre_size - 1 : 0;
    if (value == n + 1)
        return 0;
    while (i < pre_size)
    {
        vis[pre[i]] = 0;
        ++i;
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reset_vis_and_count_prefix(int value, int n, int *vis, const int *pre, int pre_size)
{
    int count = (pre_size > 0) ? (pre_size - 1) : 0;
    if (value == n + 1)
        return 0;

    int i = 0;
    while (i < pre_size) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(pre_size - i));
        vint32m1_t vidx_s = __riscv_vle32_v_i32m1((const int32_t *)(pre + i), vl);
        vuint32m1_t vidx = __riscv_vreinterpret_v_i32m1_u32m1(vidx_s);
        vuint32m1_t voff = __riscv_vsll_vx_u32m1(vidx, 2, vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vsuxei32_v_i32m1((int32_t *)vis, voff, vzero, vl);
        i += (int)vl;
    }

    return count;
}
