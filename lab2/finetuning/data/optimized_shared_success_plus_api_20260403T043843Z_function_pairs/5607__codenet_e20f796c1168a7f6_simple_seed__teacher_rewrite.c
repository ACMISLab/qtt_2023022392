/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5607
 * Dataset record id: teacher::codenet_e20f796c1168a7f6_simple_seed::grounded_direct_v1
 * sample_id: codenet_e20f796c1168a7f6_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
void init_dis(int w, int h, int sx, int sy, int INF, int dis[w][h]) {
    for (int i = 0; i < h; ++i) {
        for (int j = 0; j < w; ++j) {
            dis[j][i] = INF;
        }
    }
    if (sx >= 0 && sx < w && sy >= 0 && sy < h) {
        dis[sx][sy] = 0;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init_dis(int w, int h, int sx, int sy, int INF, int dis[w][h])
{
    if (w > 0 && h > 0) {
        int32_t *ptr = (int32_t *)&dis[0][0];
        size_t total = (size_t)w * (size_t)h;
        size_t idx = 0;
        while (idx < total) {
            size_t vl = __riscv_vsetvl_e32m1(total - idx);
            vint32m1_t v = __riscv_vmv_v_x_i32m1((int32_t)INF, vl);
            __riscv_vse32_v_i32m1(ptr + idx, v, vl);
            idx += vl;
        }
    }

    if ((unsigned)sx < (unsigned)w && (unsigned)sy < (unsigned)h) {
        dis[sx][sy] = 0;
    }
}
