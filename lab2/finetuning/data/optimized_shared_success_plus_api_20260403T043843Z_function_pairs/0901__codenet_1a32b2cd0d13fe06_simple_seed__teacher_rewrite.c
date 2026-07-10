/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0901
 * Dataset record id: teacher::codenet_1a32b2cd0d13fe06_simple_seed::grounded_direct_v1
 * sample_id: codenet_1a32b2cd0d13fe06_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: vec1d_int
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
void relax_min_dist_row(int v, int i, const int *g, int *d, int *used) {
    used[i] = 1;
    for (int j = 0; j < v; ++j) {
        int cand = d[i] + g[i * v + j];
        d[j] = (d[j] < cand) ? d[j] : cand;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void relax_min_dist_row(int v, int i, const int *g, int *d, int *used)
{
    used[i] = 1;
    if (v <= 0) return;

    const int *g_row = g + i * v;

    int di = d[i];

    for (int j = 0; j < i; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(i - j));
        vint32m1_t vd = __riscv_vle32_v_i32m1(d + j, vl);
        vint32m1_t vg = __riscv_vle32_v_i32m1(g_row + j, vl);
        vint32m1_t vcand = __riscv_vadd_vx_i32m1(vg, di, vl);
        vint32m1_t vmin = __riscv_vmin_vv_i32m1(vd, vcand, vl);
        __riscv_vse32_v_i32m1(d + j, vmin, vl);

        j += (int)vl;
    }

    if ((unsigned)i < (unsigned)v) {
        int cand_i = di + g_row[i];
        d[i] = (d[i] < cand_i) ? d[i] : cand_i;
        di = d[i];
    }

    for (int j = i + 1; j < v; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(v - j));
        vint32m1_t vd = __riscv_vle32_v_i32m1(d + j, vl);
        vint32m1_t vg = __riscv_vle32_v_i32m1(g_row + j, vl);
        vint32m1_t vcand = __riscv_vadd_vx_i32m1(vg, di, vl);
        vint32m1_t vmin = __riscv_vmin_vv_i32m1(vd, vcand, vl);
        __riscv_vse32_v_i32m1(d + j, vmin, vl);

        j += (int)vl;
    }
}
