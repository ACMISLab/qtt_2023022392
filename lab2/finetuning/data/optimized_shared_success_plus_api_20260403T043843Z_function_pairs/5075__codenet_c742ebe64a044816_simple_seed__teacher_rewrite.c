/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5075
 * Dataset record id: teacher::codenet_c742ebe64a044816_simple_seed::grounded_direct_v1
 * sample_id: codenet_c742ebe64a044816_simple_seed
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
void clear_path_cells(int *restrict coord, int cols, int *restrict loc_i, int *restrict loc_j, char c, int l) {
    int li = *loc_i;
    int lj = *loc_j;
    int di = (c == 'S') - (c == 'N');
    int dj = (c == 'E') - (c == 'W');

    if ((di != 0 || dj != 0) && l > 0) {
        int idx = li * cols + lj;
        int step = di * cols + dj;
        for (int i = 0; i < l; ++i) {
            idx += step;
            int v = coord[idx];
            coord[idx] = (v == 1) ? 0 : v;
        }
        li += di * l;
        lj += dj * l;
    }

    *loc_i = li;
    *loc_j = lj;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void clear_path_cells(int *restrict coord, int cols, int *restrict loc_i, int *restrict loc_j, char c, int l)
{
    int li = *loc_i;
    int lj = *loc_j;
    int di = (c == 'S') - (c == 'N');
    int dj = (c == 'E') - (c == 'W');

    if ((di != 0 || dj != 0) && l > 0) {
        int idx = li * cols + lj;
        int step = di * cols + dj;

        if (step == 1 || step == -1) {
            int *base;
            int n = l;

            if (step == 1) {
                base = coord + (idx + 1);
            } else {
                base = coord + (idx - l);
            }

            int off = 0;
            while (off < n) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(n - off));
                vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(base + off), vl);
                vbool32_t m = __riscv_vmseq_vx_i32m1_b32(v, 1, vl);
                vint32m1_t out = __riscv_vmerge_vxm_i32m1(v, 0, m, vl);
                __riscv_vse32_v_i32m1((int32_t *)(base + off), out, vl);
                off += (int)vl;
            }
        } else if (step == cols || step == -cols) {
            int n = l;
            ptrdiff_t stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int);
            int *p = coord + idx + step;
            while (n > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)n);
                vint32m1_t v = __riscv_vlse32_v_i32m1((const int32_t *)p, stride, vl);
                vbool32_t m = __riscv_vmseq_vx_i32m1_b32(v, 1, vl);
                vint32m1_t out = __riscv_vmerge_vxm_i32m1(v, 0, m, vl);
                __riscv_vsse32_v_i32m1((int32_t *)p, stride, out, vl);
                p += (int)vl * step;
                n -= (int)vl;
            }
        } else {
            for (int i = 0; i < l; ++i) {
                idx += step;
                int v = coord[idx];
                coord[idx] = (v == 1) ? 0 : v;
            }
        }

        li += di * l;
        lj += dj * l;
    }

    *loc_i = li;
    *loc_j = lj;
}
