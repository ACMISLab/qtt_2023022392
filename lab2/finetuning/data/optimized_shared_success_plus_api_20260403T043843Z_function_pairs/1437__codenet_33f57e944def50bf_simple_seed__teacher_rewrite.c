/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1437
 * Dataset record id: teacher::codenet_33f57e944def50bf_simple_seed::grounded_direct_v1
 * sample_id: codenet_33f57e944def50bf_simple_seed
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
void copy(int h, int w, const int *maze, int *map) {
    for (int i = 0; i < h * w; i++) {
        map[i] = maze[i];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void copy(int h, int w, const int *maze, int *map)
{
    int total = h * w;
    if (total <= 0) return;

    const int32_t *src = (const int32_t *)maze;
    int32_t *dst = (int32_t *)map;

    size_t i = 0;
    size_t n = (size_t)total;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m8(n - i);
        vint32m8_t v = __riscv_vle32_v_i32m8(src + i, vl);
        __riscv_vse32_v_i32m8(dst + i, v, vl);
        i += vl;
    }
}
