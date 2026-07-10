/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5850
 * Dataset record id: teacher::codenet_f5c7d78410cf3732_simple_seed::grounded_direct_v1
 * sample_id: codenet_f5c7d78410cf3732_simple_seed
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
int get_goal_distance(const int *d, int width, int gx, int gy) {
    int idx = gx * width + gy;
    int value = -1;
    for (int i = 0; i <= idx; ++i) {
        value = d[i];
    }
    return value;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int get_goal_distance(const int *d, int width, int gx, int gy)
{
    int idx = gx * width + gy;
    if (idx < 0) {
        return -1;
    }

    const int32_t *base = (const int32_t *)(const void *)d;
    size_t avl = (size_t)idx + 1u;
    size_t vl = __riscv_vsetvl_e32m1(avl);
    size_t start = avl - vl;

    vint32m1_t v = __riscv_vle32_v_i32m1(base + start, vl);
    vint32m1_t vlast = __riscv_vslidedown_vx_i32m1(v, vl - 1, vl);
    return (int)__riscv_vmv_x_s_i32m1_i32(vlast);
}
