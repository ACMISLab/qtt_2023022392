/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0931
 * Dataset record id: teacher::codenet_1c791b470e7292ca_simple_seed::grounded_direct_v1
 * sample_id: codenet_1c791b470e7292ca_simple_seed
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
int accumulate_path_distance(const int *d, int cols, const int *gxy, int points) {
    int ans = 0;
    for (int i = 0; i + 1 < points; ++i) {
        int x = gxy[2 * (i + 1)];
        int y = gxy[2 * (i + 1) + 1];
        ans += d[x * cols + y];
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_path_distance(const int *d, int cols, const int *gxy, int points)
{
    if (points <= 1) return 0;

    const int n = points - 1;
    const ptrdiff_t stride = (ptrdiff_t)sizeof(int) * 2;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);

    if (n < (int)vlmax) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)n);
        const int32_t *gx = (const int32_t *)(gxy + 2);
        const int32_t *gy = gx + 1;

        vint32m1_t vx = __riscv_vlse32_v_i32m1(gx, stride, vl);
        vint32m1_t vy = __riscv_vlse32_v_i32m1(gy, stride, vl);
        vint32m1_t vidx = __riscv_vmul_vx_i32m1(vx, (int32_t)cols, vl);
        vidx = __riscv_vadd_vv_i32m1(vidx, vy, vl);

        vuint32m1_t voff =
            __riscv_vsll_vx_u32m1(__riscv_vreinterpret_v_i32m1_u32m1(vidx), 2, vl);
        vint32m1_t vval = __riscv_vluxei32_v_i32m1((const int32_t *)d, voff, vl);

        vint32m1_t vsum =
            __riscv_vadd_vv_i32m1(__riscv_vmv_v_x_i32m1(0, vl), vval, vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vl);

        int32_t sum0;
        __riscv_vse32_v_i32m1(&sum0, vred, 1);
        return (int)sum0;
    }

    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);
    int i = 0;
    for (; i + (int)vlmax <= n; i += (int)vlmax) {
        size_t vl = vlmax;
        const int32_t *gx = (const int32_t *)(gxy + 2 * (i + 1));
        const int32_t *gy = gx + 1;

        vint32m1_t vx = __riscv_vlse32_v_i32m1(gx, stride, vl);
        vint32m1_t vy = __riscv_vlse32_v_i32m1(gy, stride, vl);
        vint32m1_t vidx = __riscv_vmul_vx_i32m1(vx, (int32_t)cols, vl);
        vidx = __riscv_vadd_vv_i32m1(vidx, vy, vl);

        vuint32m1_t voff =
            __riscv_vsll_vx_u32m1(__riscv_vreinterpret_v_i32m1_u32m1(vidx), 2, vl);
        vint32m1_t vval = __riscv_vluxei32_v_i32m1((const int32_t *)d, voff, vl);
        vsum = __riscv_vadd_vv_i32m1(vsum, vval, vl);
    }

    int ans = 0;
    for (int t = i; t < n; ++t) {
        int j = t + 1;
        int x = gxy[2 * j];
        int y = gxy[2 * j + 1];
        ans += d[x * cols + y];
    }

    size_t vl = vlmax;
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vl);
    int32_t sum0;
    __riscv_vse32_v_i32m1(&sum0, vred, 1);
    ans += (int)sum0;
    return ans;
}
