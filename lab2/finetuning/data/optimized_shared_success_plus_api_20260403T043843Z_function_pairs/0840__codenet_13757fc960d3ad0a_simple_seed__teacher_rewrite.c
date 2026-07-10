/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0840
 * Dataset record id: teacher::codenet_13757fc960d3ad0a_simple_seed::grounded_direct_v1
 * sample_id: codenet_13757fc960d3ad0a_simple_seed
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
void copy_map_2d(int h, int w, const int map[h][w], int map_t[h][w]) {
    for (int i = 0; i < h; ++i) {
        for (int j = 0; j < w; ++j) {
            map_t[i][j] = map[i][j];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void copy_map_2d(int h, int w, const int map[h][w], int map_t[h][w])
{
    for (int i = 0; i < h; ++i) {
        const int32_t *src = (const int32_t *)map[i];
        int32_t *dst = (int32_t *)map_t[i];
        int j = 0;
        while (j < w) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)(w - j));
            vint32m8_t v = __riscv_vle32_v_i32m8(src + j, vl);
            __riscv_vse32_v_i32m8(dst + j, v, vl);
            j += (int)vl;
        }
    }
}
