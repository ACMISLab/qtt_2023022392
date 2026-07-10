/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4817
 * Dataset record id: teacher::codenet_bbb1e6cd91d90eb8_simple_seed::grounded_direct_v1
 * sample_id: codenet_bbb1e6cd91d90eb8_simple_seed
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
int bfs(const char *grid, int h, int w, int *cheese_xy, int cheese_n) {
    for (int i = 0; i < cheese_n; ++i) {
        cheese_xy[2 * i] = -1;
        cheese_xy[2 * i + 1] = -1;
    }
    int found = 0;
    int total = h * w;
    for (int idx = 0; idx < total; ++idx) {
        char ch = grid[idx];
        if (ch >= '1' && ch <= '9') {
            int k = (int)(ch - '1');
            if (k < cheese_n) {
                if (cheese_xy[2 * k] == -1) {
                    ++found;
                }
                cheese_xy[2 * k] = idx / w;
                cheese_xy[2 * k + 1] = idx % w;
            }
        }
    }
    return found;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int bfs(const char *grid, int h, int w, int *cheese_xy, int cheese_n)
{
    int n = cheese_n * 2;
    int32_t *dst = (int32_t *)cheese_xy;
    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vl);
        __riscv_vse32_v_i32m1(dst + i, vneg1, vl);
        i += (int)vl;
    }

    int found = 0;
    int total = h * w;
    if (w > 0) {
        int row = 0;
        int col = 0;
        for (int idx = 0; idx < total; ++idx) {
            char ch = grid[idx];
            if (ch >= '1' && ch <= '9') {
                int k = (int)(ch - '1');
                if (k < cheese_n) {
                    int base = k << 1;
                    if (cheese_xy[base] == -1) {
                        ++found;
                    }
                    cheese_xy[base] = row;
                    cheese_xy[base + 1] = col;
                }
            }
            col += 1;
            if (col == w) {
                col = 0;
                row += 1;
            }
        }
    } else {
        for (int idx = 0; idx < total; ++idx) {
            char ch = grid[idx];
            if (ch >= '1' && ch <= '9') {
                int k = (int)(ch - '1');
                if (k < cheese_n) {
                    int base = k << 1;
                    if (cheese_xy[base] == -1) {
                        ++found;
                    }
                    cheese_xy[base] = idx / w;
                    cheese_xy[base + 1] = idx % w;
                }
            }
        }
    }
    return found;
}
