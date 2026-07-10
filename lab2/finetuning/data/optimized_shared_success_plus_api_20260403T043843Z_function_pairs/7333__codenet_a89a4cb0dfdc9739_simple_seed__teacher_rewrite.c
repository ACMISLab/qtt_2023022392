/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7333
 * Dataset record id: teacher::codenet_a89a4cb0dfdc9739_simple_seed::skeleton_first_v1
 * sample_id: codenet_a89a4cb0dfdc9739_simple_seed
 * split: test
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
void init_distance_simple(const int *chx, const int *chy, int i, int w, int h, int *d) {
    int sy = chy[i];
    int gx = chx[i + 1];
    int gy = chy[i + 1];
    int n = w * h;
    for (int idx = 0; idx < n; idx++) {
        d[idx] = 1000000000;
    }
    if (sy >= 0 && sy < h && chx[i] >= 0 && chx[i] < w) {
        d[sy * w + chx[i]] = 0;
    }
    if (gy < 0 || gy >= h || gx < 0 || gx >= w) {
        return;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init_distance_simple(const int *chx, const int *chy, int i, int w, int h, int *d)
{
    int sy = chy[i];
    int gx = chx[i + 1];
    int gy = chy[i + 1];
    int n = w * h;

    for (int idx = 0; idx < n; ) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(n - idx));
        vint32m8_t v = __riscv_vmv_v_x_i32m8(1000000000, vl);
        __riscv_vse32_v_i32m8((int32_t *)(d + idx), v, vl);
        idx += (int)vl;
    }

    int sx = chx[i];
    if (sy >= 0 && sy < h && sx >= 0 && sx < w) {
        d[sy * w + sx] = 0;
    }

    if (gy < 0 || gy >= h || gx < 0 || gx >= w) {
        return;
    }
}
