/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0948
 * Dataset record id: teacher::codenet_1d8b3d3a520add34_simple_seed::grounded_direct_v1
 * sample_id: codenet_1d8b3d3a520add34_simple_seed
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
int relax_min_cost_once(int h, int w, const char *mas, int *min_cost, int py, int px) {
    int base = py * w + px;
    int ret = 0;
    ret += min_cost[base];
    for (int i = 0; i < 4; i++) {
        int ny = py + (i == 0) - (i == 1);
        int nx = px + (i == 2) - (i == 3);
        if (ny < 0 || ny >= h || nx < 0 || nx >= w) continue;
        int nidx = ny * w + nx;
        if (mas[nidx] == 'X') continue;
        if (min_cost[base] + 1 < min_cost[nidx]) min_cost[nidx] = min_cost[base] + 1;
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int relax_min_cost_once(int h, int w, const char *mas, int *min_cost, int py, int px)
{
    int base = py * w + px;
    int base_cost = min_cost[base];

    uint32_t nidxs[4];
    int active = 0;

    for (int i = 0; i < 4; i++) {
        int ny = py + (i == 0) - (i == 1);
        int nx = px + (i == 2) - (i == 3);
        if (ny < 0 || ny >= h || nx < 0 || nx >= w) continue;
        int nidx = ny * w + nx;
        if (mas[nidx] == 'X') continue;
        nidxs[active] = (uint32_t)nidx;
        active++;
    }

    if (active > 0) {
        int cand = base_cost + 1;
        size_t vl = __riscv_vsetvl_e32m1((size_t)active);
        vuint32m1_t vidx = __riscv_vle32_v_u32m1(nidxs, vl);
        vuint32m1_t voff = __riscv_vsll_vx_u32m1(vidx, 2, vl);

        vint32m1_t v_old = __riscv_vluxei32_v_i32m1((const int32_t *)(const void *)min_cost, voff, vl);
        vint32m1_t v_new = __riscv_vmin_vx_i32m1(v_old, cand, vl);
        __riscv_vsuxei32_v_i32m1((int32_t *)(void *)min_cost, voff, v_new, vl);
    }

    return base_cost;
}
