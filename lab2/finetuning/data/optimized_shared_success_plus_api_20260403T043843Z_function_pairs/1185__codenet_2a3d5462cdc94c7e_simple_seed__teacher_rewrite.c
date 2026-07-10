/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1185
 * Dataset record id: teacher::codenet_2a3d5462cdc94c7e_simple_seed::grounded_direct_v1
 * sample_id: codenet_2a3d5462cdc94c7e_simple_seed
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
void dfs(int h, int w, int *restrict f, int y, int x) {
    for (int k = 0; k < 9; ++k) {
        int ny = y + (k / 3) - 1;
        int nx = x + (k % 3) - 1;
        if ((unsigned)ny < (unsigned)h && (unsigned)nx < (unsigned)w) {
            int idx = ny * w + nx;
            int v = f[idx];
            f[idx] = (v == 1) ? 0 : v;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void dfs(int h, int w, int *restrict f, int y, int x)
{
    for (int dy = -1; dy <= 1; ++dy) {
        int ny = y + dy;
        if ((unsigned)ny >= (unsigned)h) continue;

        int start = x - 1;
        if (start < 0) start = 0;
        int end = x + 2;
        if (end > w) end = w;

        int n = end - start;
        if (n <= 0) continue;

        int32_t *row = (int32_t *)(void *)f + ny * w + start;

        size_t vl = __riscv_vsetvl_e32m1((size_t)n);
        vint32m1_t v = __riscv_vle32_v_i32m1(row, vl);
        vbool32_t is_one = __riscv_vmseq_vx_i32m1_b32(v, 1, vl);
        vint32m1_t v_out = __riscv_vmerge_vxm_i32m1(v, 0, is_one, vl);
        __riscv_vse32_v_i32m1(row, v_out, vl);
    }
}
