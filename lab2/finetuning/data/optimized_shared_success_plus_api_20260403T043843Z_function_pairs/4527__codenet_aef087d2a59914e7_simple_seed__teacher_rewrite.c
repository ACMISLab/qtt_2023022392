/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4527
 * Dataset record id: teacher::codenet_aef087d2a59914e7_simple_seed::grounded_direct_v1
 * sample_id: codenet_aef087d2a59914e7_simple_seed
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
int bfs(int sx, int sy, int w, int h, int *d) {
    int n;
    if (sx < 0 || sy < 0 || sx >= w || sy >= h) {
        return -1;
    }
    n = w * h;
    for (int i = 0; i < n; i++) {
        d[i] = 1000000000;
    }
    d[sy * w + sx] = 0;
    return d[sy * w + sx];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int bfs(int sx, int sy, int w, int h, int *d)
{
    int n;
    if (sx < 0 || sy < 0 || sx >= w || sy >= h) {
        return -1;
    }

    n = w * h;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(n - i));
        vint32m8_t v = __riscv_vmv_v_x_i32m8(1000000000, vl);
        __riscv_vse32_v_i32m8((int32_t *)(d + i), v, vl);
        i += (int)vl;
    }

    d[sy * w + sx] = 0;
    return d[sy * w + sx];
}
