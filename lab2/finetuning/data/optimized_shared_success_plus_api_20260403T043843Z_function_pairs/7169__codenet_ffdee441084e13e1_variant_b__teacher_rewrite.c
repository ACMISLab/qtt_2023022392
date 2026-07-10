/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7169
 * Dataset record id: teacher::codenet_ffdee441084e13e1_variant_b::grounded_direct_v1
 * sample_id: codenet_ffdee441084e13e1_variant_b
 * split: val
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
void init_parity_neighbor_field(const int *src, int *dst, int rows, int cols, int stride) {
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int idx = r * stride + c;
            if (r == 0 || c == 0 || r == rows - 1 || c == cols - 1) {
                dst[idx] = 0;
            } else {
                int neighbor_sum = src[(r - 1) * stride + c]
                                 + src[(r + 1) * stride + c]
                                 + src[r * stride + (c - 1)]
                                 + src[r * stride + (c + 1)];
                int parity = (src[idx] & 1);
                dst[idx] = parity ? neighbor_sum : -neighbor_sum;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init_parity_neighbor_field(const int *src, int *dst, int rows, int cols, int stride)
{
    const int32_t *s32 = (const int32_t *)src;
    int32_t *d32 = (int32_t *)dst;

    if (rows <= 0 || cols <= 0) return;

    for (int r = 0; r < rows; ++r) {
        int base_r = r * stride;

        if (r == 0 || r == rows - 1) {
            for (int c = 0; c < cols; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vse32_v_i32m1(d32 + base_r + c, vz, vl);
                c += (int)vl;
            }
            continue;
        }

        d32[base_r + 0] = 0;
        if (cols > 1) d32[base_r + (cols - 1)] = 0;
        if (cols <= 2) continue;

        int base_rm1 = (r - 1) * stride;
        int base_rp1 = (r + 1) * stride;

        for (int c = 1; c < cols - 1; ) {
            int remaining = (cols - 1) - c;
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

            vint32m1_t vup    = __riscv_vle32_v_i32m1(s32 + base_rm1 + c, vl);
            vint32m1_t vdown  = __riscv_vle32_v_i32m1(s32 + base_rp1 + c, vl);
            vint32m1_t vleft  = __riscv_vle32_v_i32m1(s32 + base_r + (c - 1), vl);
            vint32m1_t vright = __riscv_vle32_v_i32m1(s32 + base_r + (c + 1), vl);
            vint32m1_t vctr   = __riscv_vle32_v_i32m1(s32 + base_r + c, vl);

            vint32m1_t vsum = __riscv_vadd_vv_i32m1(vup, vdown, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vleft, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vright, vl);

            vint32m1_t vpar = __riscv_vand_vx_i32m1(vctr, 1, vl);
            vbool32_t m = __riscv_vmseq_vx_i32m1_b32(vpar, 1, vl);

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vneg = __riscv_vsub_vv_i32m1(vzero, vsum, vl);
            vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vneg, vsum, m, vl);
            __riscv_vse32_v_i32m1(d32 + base_r + c, vout, vl);

            c += (int)vl;
        }
    }
}
