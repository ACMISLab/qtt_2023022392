/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3985
 * Dataset record id: teacher::codenet_98f518345dfbee97_simple_seed::grounded_direct_v1
 * sample_id: codenet_98f518345dfbee97_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
 * profile_bucket: mat2d_int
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
int bfs(int sx, int sy, int h, int w, int *d) {
    int n = h * w;
    for (int i = 0; i < n; ++i) {
        d[i] = 0x3f3f3f3f;
    }
    d[sx * w + sy] = 0;
    return d[sx * w + sy];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int bfs(int sx, int sy, int h, int w, int *d)
{
    int n = h * w;
    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vfill = __riscv_vmv_v_x_i32m1((int32_t)0x3f3f3f3f, vlmax);

    int i = 0;
    while (i + (int)vlmax <= n) {
        __riscv_vse32_v_i32m1((int32_t *)d + i, vfill, vlmax);
        i += (int)vlmax;
    }
    if (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        __riscv_vse32_v_i32m1((int32_t *)d + i, vfill, vl);
    }

    int idx = sx * w + sy;
    d[idx] = 0;
    return d[idx];
}
