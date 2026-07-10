/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4834
 * Dataset record id: teacher::codenet_bd10573ff23f963e_simple_seed::grounded_direct_v1
 * sample_id: codenet_bd10573ff23f963e_simple_seed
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
void initialize_distance(int h, int w, int d[h][w], int INF) {
    for (int i = 0; i < h; i++) {
        for (int j = 0; j < w; j++) {
            d[i][j] = INF;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void initialize_distance(int h, int w, int d[h][w], int INF)
{
    if (h <= 0 || w <= 0) {
        return;
    }

    int32_t *p = (int32_t *)&d[0][0];
    size_t n = (size_t)h * (size_t)w;

    size_t idx = 0;
    while (idx < n) {
        size_t vl = __riscv_vsetvl_e32m1(n - idx);
        vint32m1_t v = __riscv_vmv_v_x_i32m1((int32_t)INF, vl);
        __riscv_vse32_v_i32m1(p + idx, v, vl);
        idx += vl;
    }
}
