/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1435
 * Dataset record id: teacher::codenet_33c9dd6c4f708f8d_simple_seed::grounded_direct_v1
 * sample_id: codenet_33c9dd6c4f708f8d_simple_seed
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
void dfs(int h, int w, int *restrict c, int i, int j) {
    if ((unsigned)i >= (unsigned)h || (unsigned)j >= (unsigned)w) {
        return;
    }

    int center = i * w + j;
    c[center] = 0;

    for (int k = 0; k < 9; ++k) {
        int nx = i + (k / 3) - 1;
        int ny = j + (k % 3) - 1;
        int in_bounds = ((unsigned)nx < (unsigned)h) && ((unsigned)ny < (unsigned)w);
        int idx = in_bounds ? (nx * w + ny) : center;
        int v = c[idx];
        c[idx] = (in_bounds && v == 1) ? 0 : v;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void dfs(int h, int w, int *restrict c, int i, int j)
{
    if ((unsigned)i >= (unsigned)h || (unsigned)j >= (unsigned)w) {
        return;
    }

    int center = i * w + j;
    c[center] = 0;

    int start = j - 1;
    int end = j + 2;
    if (start < 0) start = 0;
    if (end > w) end = w;
    int len = end - start;
    if (len <= 0) {
        return;
    }

    for (int nx = i - 1; nx <= i + 1; ++nx) {
        if ((unsigned)nx >= (unsigned)h) {
            continue;
        }
        int *row = c + nx * w + start;
        size_t vl = __riscv_vsetvl_e32m1((size_t)len);
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)row, vl);
        vbool32_t m = __riscv_vmseq_vx_i32m1_b32(v, 1, vl);
        vint32m1_t out = __riscv_vmerge_vxm_i32m1(v, 0, m, vl);
        __riscv_vse32_v_i32m1((int32_t *)row, out, vl);
    }
}
