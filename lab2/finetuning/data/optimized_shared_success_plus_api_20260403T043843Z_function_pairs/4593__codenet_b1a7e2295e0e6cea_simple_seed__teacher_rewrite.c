/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4593
 * Dataset record id: teacher::codenet_b1a7e2295e0e6cea_simple_seed::grounded_direct_v1
 * sample_id: codenet_b1a7e2295e0e6cea_simple_seed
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
void init_len(int H, int W, int INF, int len[H][W]) {
    for (int i = 0; i < H; ++i) {
        for (int j = 0; j < W; ++j) {
            len[i][j] = INF;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init_len(int H, int W, int INF, int len[H][W])
{
    int32_t *p = (int32_t *)&len[0][0];
    size_t n = (size_t)H * (size_t)W;
    size_t i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m8(n - i);
        vint32m8_t v = __riscv_vmv_v_x_i32m8((int32_t)INF, vl);
        __riscv_vse32_v_i32m8(p + i, v, vl);
        i += vl;
    }
}
