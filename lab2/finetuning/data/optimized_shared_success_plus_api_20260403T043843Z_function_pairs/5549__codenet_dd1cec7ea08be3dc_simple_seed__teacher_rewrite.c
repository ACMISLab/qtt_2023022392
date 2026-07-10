/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5549
 * Dataset record id: teacher::codenet_dd1cec7ea08be3dc_simple_seed::grounded_direct_v1
 * sample_id: codenet_dd1cec7ea08be3dc_simple_seed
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
void fall(int h, int w, int *restrict a) {
    for (int i = h - 1; i > 0; --i) {
        for (int j = 0; j < w; ++j) {
            int dst = i * w + j;
            if (a[dst] == 0) {
                int k = i;
                while (k >= 0 && a[k * w + j] == 0) {
                    --k;
                }
                if (k >= 0) {
                    int src = k * w + j;
                    a[dst] = a[src];
                    a[src] = 0;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void fall(int h, int w, int *restrict a)
{
    if (h <= 1 || w <= 0) return;

    const uint32_t w_u32 = (uint32_t)w;

    for (int col = 0; col < w; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(w - col));

        const vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        const vuint32m1_t vcol = __riscv_vadd_vx_u32m1(vid, (uint32_t)col, vl);

        vint32m1_t vwrite = __riscv_vmv_v_x_i32m1(h - 1, vl);
        const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

        for (int row = h - 1; row >= 0; --row) {
            int32_t *row_ptr = (int32_t *)(a + (size_t)row * (size_t)w + (size_t)col);

            const vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)row_ptr, vl);
            __riscv_vse32_v_i32m1(row_ptr, vzero, vl);

            const vbool32_t m_nz = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);

            const vuint32m1_t vwrite_u =
                __riscv_vreinterpret_v_i32m1_u32m1(vwrite);
            const vuint32m1_t vrow_mul =
                __riscv_vmul_vx_u32m1(vwrite_u, w_u32, vl);
            const vuint32m1_t vdest_elem =
                __riscv_vadd_vv_u32m1(vrow_mul, vcol, vl);
            const vuint32m1_t vdest_bytes =
                __riscv_vsll_vx_u32m1(vdest_elem, 2, vl);

            __riscv_vsoxei32_v_i32m1_m(m_nz, (int32_t *)a, vdest_bytes, v, vl);
            vwrite = __riscv_vsub_vx_i32m1_m(m_nz, vwrite, 1, vl);
        }

        col += (int)vl;
    }
}
