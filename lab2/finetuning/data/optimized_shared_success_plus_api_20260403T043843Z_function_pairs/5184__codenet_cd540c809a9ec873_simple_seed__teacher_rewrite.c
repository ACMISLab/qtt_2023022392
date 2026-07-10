/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5184
 * Dataset record id: teacher::codenet_cd540c809a9ec873_simple_seed::grounded_direct_v1
 * sample_id: codenet_cd540c809a9ec873_simple_seed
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
int dfs(int start, int h, int w, int t[h][w], const int *cx, int inf) {
    for (int i = 0; i < h; i++) {
        for (int j = 0; j < w; j++) {
            t[i][j] = inf;
        }
    }
    int sx = cx[start];
    return sx;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int dfs(int start, int h, int w, int t[h][w], const int *cx, int inf)
{
    for (int i = 0; i < h; i++) {
        int32_t *row = (int32_t *)t[i];
        int j = 0;
        while (j < w) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)(w - j));
            vint32m8_t v = __riscv_vmv_v_x_i32m8((int32_t)inf, vl);
            __riscv_vse32_v_i32m8(row + j, v, vl);
            j += (int)vl;
        }
    }
    int sx = cx[start];
    return sx;
}
