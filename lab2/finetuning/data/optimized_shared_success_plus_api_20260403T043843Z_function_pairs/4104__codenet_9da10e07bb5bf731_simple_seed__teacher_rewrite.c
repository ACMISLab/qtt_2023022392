/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4104
 * Dataset record id: teacher::codenet_9da10e07bb5bf731_simple_seed::grounded_direct_v1
 * sample_id: codenet_9da10e07bb5bf731_simple_seed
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
void clear_path_cells(int *restrict coord, int width, int *restrict loc_i, int *restrict loc_j, char c, int l) {
    int di = (c == 'S') ? -1 : (c == 'N') ? 1 : 0;
    int dj = (c == 'E') ? 1 : (c == 'W') ? -1 : 0;
    int steps = (di != 0 || dj != 0) ? l : 0;
    int row = *loc_i;
    int col = *loc_j;

    for (int i = 0; i < steps; ++i) {
        row += di;
        col += dj;
        int idx = row * width + col;
        int v = coord[idx];
        coord[idx] = (v == 1) ? 0 : v;
    }

    *loc_i = row;
    *loc_j = col;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void clear_path_cells(int *restrict coord, int width, int *restrict loc_i, int *restrict loc_j, char c, int l)
{
    int di = (c == 'S') ? -1 : (c == 'N') ? 1 : 0;
    int dj = (c == 'E') ? 1 : (c == 'W') ? -1 : 0;
    int steps = (di != 0 || dj != 0) ? l : 0;
    int row = *loc_i;
    int col = *loc_j;

    if (steps > 0) {
        int stride = di * width + dj;
        ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
        int idx_start = row * width + col;

        for (int i = 0; i < steps; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(steps - i));
            int *p = coord + idx_start + (i + 1) * stride;

            vint32m1_t v = __riscv_vlse32_v_i32m1(p, byte_stride, vl);
            vbool32_t is1 = __riscv_vmseq_vx_i32m1_b32(v, 1, vl);
            v = __riscv_vmerge_vxm_i32m1(v, 0, is1, vl);
            __riscv_vsse32_v_i32m1(p, byte_stride, v, vl);

            i += (int)vl;
        }

        row += di * steps;
        col += dj * steps;
    }

    *loc_i = row;
    *loc_j = col;
}
