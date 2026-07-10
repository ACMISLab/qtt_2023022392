/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2883
 * Dataset record id: teacher::codenet_6a1b0962cadf382e_simple_seed::grounded_direct_v1
 * sample_id: codenet_6a1b0962cadf382e_simple_seed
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
int query_distance(const int *b, int cols, const int *x, const int *y, int e)
{
    int i;
    int ans = 0;
    for (i = 0; i <= e; ++i) {
        ans = b[x[i] * cols + y[i]];
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int query_distance(const int *b, int cols, const int *x, const int *y, int e)
{
    if (e < 0) return 0;

    if (e == 0) {
        return b[x[0] * cols + y[0]];
    }

    size_t vl = __riscv_vsetvl_e32m1((size_t)2);

    vint32m1_t vx = __riscv_vle32_v_i32m1((const int32_t *)(x + (e - 1)), vl);
    vint32m1_t vy = __riscv_vle32_v_i32m1((const int32_t *)(y + (e - 1)), vl);

    vint32m1_t vidx = __riscv_vmul_vx_i32m1(vx, (int32_t)cols, vl);
    vidx = __riscv_vadd_vv_i32m1(vidx, vy, vl);
    int idx = __riscv_vmv_x_s_i32m1_i32(__riscv_vslide1down_vx_i32m1(vidx, 0, vl));

    return b[idx];
}
