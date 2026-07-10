/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2590
 * Dataset record id: teacher::codenet_5df6927cad8ad2b1_simple_seed::grounded_direct_v1
 * sample_id: codenet_5df6927cad8ad2b1_simple_seed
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
void dfs(int *restrict vvi, int w, int h, int x, int y) {
    if ((unsigned)x < (unsigned)w && (unsigned)y < (unsigned)h) {
        vvi[y * w + x] = 0;
        for (int j = -1; j <= 1; ++j) {
            int ny = y + j;
            for (int i = -1; i <= 1; ++i) {
                int nx = x + i;
                int in_bounds = ((unsigned)nx < (unsigned)w) && ((unsigned)ny < (unsigned)h);
                if (in_bounds) {
                    int idx = ny * w + nx;
                    int v = vvi[idx];
                    vvi[idx] = (v != 0) ? 0 : v;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void dfs(int *restrict vvi, int w, int h, int x, int y) {
    if (!((unsigned)x < (unsigned)w && (unsigned)y < (unsigned)h)) {
        return;
    }

    int start = x - 1;
    if (start < 0) {
        start = 0;
    }
    int end = x + 1;
    if (end >= w) {
        end = w - 1;
    }
    int len = end - start + 1;

    size_t vl = __riscv_vsetvl_e32m1((size_t)len);
    vint32m1_t zeros = __riscv_vmv_v_x_i32m1(0, vl);

    for (int ny = y - 1; ny <= y + 1; ++ny) {
        if ((unsigned)ny < (unsigned)h) {
            int32_t *ptr = (int32_t *)(vvi + ny * w + start);
            __riscv_vse32_v_i32m1(ptr, zeros, vl);
        }
    }
}
