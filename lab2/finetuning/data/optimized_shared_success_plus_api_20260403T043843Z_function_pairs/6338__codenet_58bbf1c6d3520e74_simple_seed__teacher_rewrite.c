/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6338
 * Dataset record id: teacher::codenet_58bbf1c6d3520e74_simple_seed::skeleton_first_v1
 * sample_id: codenet_58bbf1c6d3520e74_simple_seed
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
void dfs(int *area, int h, int w, int i, int j) {
    for (int n = 0; n < 4; ++n) {
        int x = j + (n == 0) - (n == 1);
        int y = i + (n == 2) - (n == 3);
        if (x >= 0 && x < w && y >= 0 && y < h) {
            int idx = y * w + x;
            int v = area[idx];
            area[idx] = (v == 1) ? 2 : v;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void dfs(int *area, int h, int w, int i, int j)
{
    int idxs[4];
    int count = 0;

    int x = j + 1;
    int y = i;
    if (x >= 0 && x < w && y >= 0 && y < h) idxs[count++] = y * w + x;
    x = j - 1;
    y = i;
    if (x >= 0 && x < w && y >= 0 && y < h) idxs[count++] = y * w + x;
    x = j;
    y = i + 1;
    if (x >= 0 && x < w && y >= 0 && y < h) idxs[count++] = y * w + x;
    x = j;
    y = i - 1;
    if (x >= 0 && x < w && y >= 0 && y < h) idxs[count++] = y * w + x;

    if (!count) return;

    size_t vl = __riscv_vsetvl_e32m1((size_t)count);
    vuint32m1_t vidx = __riscv_vle32_v_u32m1((const uint32_t *)idxs, vl);
    vuint32m1_t offs = __riscv_vmul_vx_u32m1(vidx, (uint32_t)4, vl);

    vint32m1_t v = __riscv_vloxei32_v_i32m1((const int32_t *)area, offs, vl);
    vbool32_t m = __riscv_vmseq_vx_i32m1_b32(v, 1, vl);
    vint32m1_t v_out = __riscv_vadd_vx_i32m1_m(m, v, 1, vl);
    __riscv_vsoxei32_v_i32m1((int32_t *)area, offs, v_out, vl);
}
