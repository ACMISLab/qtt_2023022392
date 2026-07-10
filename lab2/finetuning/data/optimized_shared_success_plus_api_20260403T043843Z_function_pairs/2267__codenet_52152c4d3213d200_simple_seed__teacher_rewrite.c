/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2267
 * Dataset record id: teacher::codenet_52152c4d3213d200_simple_seed::grounded_direct_v1
 * sample_id: codenet_52152c4d3213d200_simple_seed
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
int clear_path_ew(int *restrict coord, int width, int loc_i, int loc_j, int l, char c) {
    if (c == 'E' || c == 'W') {
        int dir = (c == 'W') ? -1 : 1;
        int base = loc_i * width;
        for (int i = 0; i < l; ++i) {
            loc_j += dir;
            int idx = base + loc_j;
            int v = coord[idx];
            coord[idx] = (v == 1) ? 0 : v;
        }
    }
    return loc_j;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int clear_path_ew(int *restrict coord, int width, int loc_i, int loc_j, int l, char c)
{
    if (c == 'E' || c == 'W') {
        if (l > 0) {
            int dir = (c == 'W') ? -1 : 1;
            int base = loc_i * width;
            int start_j = (dir == 1) ? (loc_j + 1) : (loc_j - l);
            int end_j = loc_j + dir * l;

            int32_t *p = (int32_t *)coord + base + start_j;
            int remaining = l;
            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e32m4((size_t)remaining);
                vint32m4_t v = __riscv_vle32_v_i32m4(p, vl);
                vbool8_t m_eq1 = __riscv_vmseq_vx_i32m4_b8(v, (int32_t)1, vl);
                vint32m4_t out = __riscv_vmerge_vxm_i32m4(v, (int32_t)0, m_eq1, vl);
                __riscv_vse32_v_i32m4(p, out, vl);
                p += vl;
                remaining -= (int)vl;
            }
            return end_j;
        }
    }
    return loc_j;
}
