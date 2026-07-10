/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5051
 * Dataset record id: teacher::codenet_c5c9e5e587770f7a_simple_seed::grounded_direct_v1
 * sample_id: codenet_c5c9e5e587770f7a_simple_seed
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
void func_Juge(char c, int l, int *restrict loc_i, int loc_j, int width, int *restrict coord) {
    int start = *loc_i;
    if (c == 'N') {
        for (int i = 0; i < l; ++i) {
            int row = start + i + 1;
            int idx = row * width + loc_j;
            int v = coord[idx];
            coord[idx] = (v == 1) ? 0 : v;
        }
        *loc_i = start + l;
    } else if (c == 'S') {
        for (int i = 0; i < l; ++i) {
            int row = start - i - 1;
            int idx = row * width + loc_j;
            int v = coord[idx];
            coord[idx] = (v == 1) ? 0 : v;
        }
        *loc_i = start - l;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void func_Juge(char c, int l, int *restrict loc_i, int loc_j, int width, int *restrict coord)
{
    int start = *loc_i;

    if (c == 'N') {
        if (l > 0) {
            int i = 0;
            int32_t *base = (int32_t *)coord + ((ptrdiff_t)start + 1) * (ptrdiff_t)width + (ptrdiff_t)loc_j;
            ptrdiff_t stride = (ptrdiff_t)width * (ptrdiff_t)sizeof(int32_t);

            while (i < l) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(l - i));

                vint32m1_t v = __riscv_vlse32_v_i32m1((const int32_t *)base, stride, vl);
                vbool32_t m_eq1 = __riscv_vmseq_vx_i32m1_b32(v, 1, vl);
                vint32m1_t out = __riscv_vmerge_vxm_i32m1(v, 0, m_eq1, vl);
                __riscv_vsse32_v_i32m1(base, stride, out, vl);

                base += (ptrdiff_t)vl * (ptrdiff_t)width;
                i += (int)vl;
            }
        }
        *loc_i = start + l;
    } else if (c == 'S') {
        if (l > 0) {
            int i = 0;
            int32_t *base = (int32_t *)coord + ((ptrdiff_t)start - 1) * (ptrdiff_t)width + (ptrdiff_t)loc_j;
            ptrdiff_t stride = -(ptrdiff_t)width * (ptrdiff_t)sizeof(int32_t);

            while (i < l) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(l - i));

                vint32m1_t v = __riscv_vlse32_v_i32m1((const int32_t *)base, stride, vl);
                vbool32_t m_eq1 = __riscv_vmseq_vx_i32m1_b32(v, 1, vl);
                vint32m1_t out = __riscv_vmerge_vxm_i32m1(v, 0, m_eq1, vl);
                __riscv_vsse32_v_i32m1(base, stride, out, vl);

                base -= (ptrdiff_t)vl * (ptrdiff_t)width;
                i += (int)vl;
            }
        }
        *loc_i = start - l;
    }
}
