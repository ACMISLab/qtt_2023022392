/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3951
 * Dataset record id: teacher::codenet_96df653c171e13d1_simple_seed::grounded_direct_v1
 * sample_id: codenet_96df653c171e13d1_simple_seed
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
int bfs(int H, int W, int *vis, int s) {
    for (int i = 0; i < H; i++) {
        for (int j = 0; j < W; j++) {
            vis[i * W + j] = -1;
        }
    }
    vis[s] = 0;
    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int bfs(int H, int W, int *vis, int s)
{
    size_t n = (size_t)H * (size_t)W;
    int32_t *p = (int32_t *)vis;

    size_t idx = 0;
    while (idx < n) {
        size_t vl = __riscv_vsetvl_e32m8(n - idx);
        vint32m8_t vneg1 = __riscv_vmv_v_x_i32m8(-1, vl);
        __riscv_vse32_v_i32m8(p + idx, vneg1, vl);
        idx += vl;
    }

    vis[s] = 0;
    return 0;
}
