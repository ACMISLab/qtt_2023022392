/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3811
 * Dataset record id: teacher::codenet_923ab3ccf47b5d3c_simple_seed::grounded_direct_v1
 * sample_id: codenet_923ab3ccf47b5d3c_simple_seed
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
void dfs(int i, int j, int h, int w, char *t) {
    int di, dj;
    if (i < 0 || i >= h || j < 0 || j >= w) {
        return;
    }
    t[i * w + j] = '*';
    for (di = -1; di <= 1; ++di) {
        for (dj = -1; dj <= 1; ++dj) {
            int ni = i + di;
            int nj = j + dj;
            if (di != dj && di + dj != 0 &&
                ni >= 0 && ni < h &&
                nj >= 0 && nj < w &&
                t[ni * w + nj] == '.') {
                t[ni * w + nj] = '*';
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
#include <riscv_vector.h>
#include <stddef.h>
#include <stdint.h>

void dfs(int i, int j, int h, int w, char *t) {
    if ((unsigned)i >= (unsigned)h || (unsigned)j >= (unsigned)w) {
        return;
    }

    uint32_t center = (uint32_t)(i * w + j);
    t[center] = '*';

    uint32_t idx0 = (i > 0) ? (center - (uint32_t)w) : center;
    uint32_t idx1 = (j > 0) ? (center - 1u) : center;
    uint32_t idx2 = (j + 1 < w) ? (center + 1u) : center;
    uint32_t idx3 = (i + 1 < h) ? (center + (uint32_t)w) : center;

    uint32_t idx_arr[4] = {idx0, idx1, idx2, idx3};

    const size_t vl = 4;
    vuint32m4_t vidx = __riscv_vle32_v_u32m4(idx_arr, vl);

    vuint8m1_t vals =
        __riscv_vluxei32_v_u8m1((const uint8_t *)t, vidx, vl);
    vbool8_t is_dot = __riscv_vmseq_vx_u8m1_b8(vals, (uint8_t)'.', vl);

    vuint8m1_t vstar = __riscv_vmv_v_x_u8m1((uint8_t)'*', vl);
    vuint8m1_t out = __riscv_vmerge_vvm_u8m1(vals, vstar, is_dot, vl);

    __riscv_vsuxei32_v_u8m1((uint8_t *)t, vidx, out, vl);
}
