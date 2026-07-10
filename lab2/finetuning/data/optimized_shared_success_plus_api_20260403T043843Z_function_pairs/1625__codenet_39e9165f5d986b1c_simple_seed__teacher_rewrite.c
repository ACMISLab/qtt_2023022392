/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1625
 * Dataset record id: teacher::codenet_39e9165f5d986b1c_simple_seed::grounded_direct_v1
 * sample_id: codenet_39e9165f5d986b1c_simple_seed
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
void solve(int *maze, int w, int h, int x, int y) {
    int center = y * w + x;
    maze[center] = 0;
    for (int i = 0; i < 9; ++i) {
        int ox = i % 3 - 1;
        int oy = i / 3 - 1;
        int nx = x + ox;
        int ny = y + oy;
        if ((ox != 0 || oy != 0) && nx >= 0 && nx < w && ny >= 0 && ny < h) {
            int idx = ny * w + nx;
            int v = maze[idx];
            maze[idx] = (v == 1) ? 0 : v;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void solve(int *maze, int w, int h, int x, int y)
{
    int center = y * w + x;
    maze[center] = 0;

    for (int oy = -1; oy <= 1; ++oy) {
        int ny = y + oy;
        if (ny < 0 || ny >= h) continue;

        int nx0 = x - 1;
        int nx1 = x + 1;
        if (nx0 < 0) nx0 = 0;
        if (nx1 >= w) nx1 = w - 1;

        int len_i = nx1 - nx0 + 1;
        if (len_i <= 0) continue;

        int32_t *p = (int32_t *)(maze + ny * w + nx0);
        size_t remaining = (size_t)len_i;

        while (remaining) {
            size_t vl = __riscv_vsetvl_e32m1(remaining);

            vint32m1_t v = __riscv_vle32_v_i32m1(p, vl);
            vbool32_t is_one = __riscv_vmseq_vx_i32m1_b32(v, 1, vl);
            vint32m1_t out = __riscv_vmerge_vxm_i32m1(v, 0, is_one, vl);
            __riscv_vse32_v_i32m1(p, out, vl);

            p += vl;
            remaining -= vl;
        }
    }
}
