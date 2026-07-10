/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2071
 * Dataset record id: teacher::codenet_4a68b2840e306951_simple_seed::grounded_direct_v1
 * sample_id: codenet_4a68b2840e306951_simple_seed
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
void init_vis_and_queue(int H, int W, int *vis, int s, int *que, int *qsize) {
    for (int i = 0; i < H; i++) {
        for (int j = 0; j < W; j++) {
            vis[i * W + j] = -1;
        }
    }
    que[0] = s;
    *qsize = 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init_vis_and_queue(int H, int W, int *vis, int s, int *que, int *qsize) {
    if (H > 0 && W > 0) {
        size_t n = (size_t)H * (size_t)W;
        size_t idx = 0;
        int32_t *p = (int32_t *)vis;
        while (idx < n) {
            size_t vl = __riscv_vsetvl_e32m4(n - idx);
            vint32m4_t vneg1 = __riscv_vmv_v_x_i32m4((int32_t)-1, vl);
            __riscv_vse32_v_i32m4(p + idx, vneg1, vl);
            idx += vl;
        }
    }
    que[0] = s;
    *qsize = 1;
}
