/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4329
 * Dataset record id: teacher::codenet_a5aa25c2229cbecb_variant_b::grounded_direct_v1
 * sample_id: codenet_a5aa25c2229cbecb_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int neighborhood_common_divisor_3x3(const int *input, int rows, int cols, int in_stride, int *output, int out_stride) {
    if (!input || !output || rows < 3 || cols < 3 || in_stride < cols || out_stride < (cols - 2)) {
        return 0;
    }

    int out_rows = rows - 2;
    int out_cols = cols - 2;

    for (int r = 1; r < rows - 1; ++r) {
        for (int c = 1; c < cols - 1; ++c) {
            int vals[9];
            int k = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                for (int dc = -1; dc <= 1; ++dc) {
                    int v = input[(r + dr) * in_stride + (c + dc)];
                    if (v < 0) {
                        v = -v;
                    }
                    vals[k++] = v;
                }
            }

            int g = vals[0];
            for (int i = 1; i < 9; ++i) {
                int a = g;
                int b = vals[i];

                if (a == 0) {
                    g = b;
                    continue;
                }
                if (b == 0) {
                    continue;
                }

                int low = (a < b) ? a : b;
                int found = 1;
                for (int d = low; d > 1; --d) {
                    if (a % d == 0 && b % d == 0) {
                        found = d;
                        break;
                    }
                }
                g = found;
            }

            output[(r - 1) * out_stride + (c - 1)] = g;
        }
    }

    return out_rows * out_cols;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int neighborhood_common_divisor_3x3(const int *input, int rows, int cols, int in_stride, int *output, int out_stride)
{
    if (!input || !output || rows < 3 || cols < 3 || in_stride < cols || out_stride < (cols - 2)) {
        return 0;
    }

    int out_rows = rows - 2;
    int out_cols = cols - 2;

    for (int r = 1; r < rows - 1; ++r) {
        int *out_row = output + (r - 1) * out_stride;
        const int *row0 = input + (r - 1) * in_stride;
        const int *row1 = input + r * in_stride;
        const int *row2 = input + (r + 1) * in_stride;

        for (int c = 1; c < cols - 1; ) {
            size_t avl = (size_t)((cols - 1) - c);
            size_t vl = __riscv_vsetvl_e32m1(avl);

            vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0u, vl);
            vuint32m1_t vG = vzero;

            const uint32_t *p00 = (const uint32_t *)(row0 + c - 1);
            const uint32_t *p01 = (const uint32_t *)(row0 + c);
            const uint32_t *p02 = (const uint32_t *)(row0 + c + 1);
            const uint32_t *p10 = (const uint32_t *)(row1 + c - 1);
            const uint32_t *p11 = (const uint32_t *)(row1 + c);
            const uint32_t *p12 = (const uint32_t *)(row1 + c + 1);
            const uint32_t *p20 = (const uint32_t *)(row2 + c - 1);
            const uint32_t *p21 = (const uint32_t *)(row2 + c);
            const uint32_t *p22 = (const uint32_t *)(row2 + c + 1);

            vuint32m1_t v00 = __riscv_vle32_v_u32m1(p00, vl);
            vuint32m1_t v01 = __riscv_vle32_v_u32m1(p01, vl);
            vuint32m1_t v02 = __riscv_vle32_v_u32m1(p02, vl);
            vuint32m1_t v10 = __riscv_vle32_v_u32m1(p10, vl);
            vuint32m1_t v11 = __riscv_vle32_v_u32m1(p11, vl);
            vuint32m1_t v12 = __riscv_vle32_v_u32m1(p12, vl);
            vuint32m1_t v20 = __riscv_vle32_v_u32m1(p20, vl);
            vuint32m1_t v21 = __riscv_vle32_v_u32m1(p21, vl);
            vuint32m1_t v22 = __riscv_vle32_v_u32m1(p22, vl);

            vuint32m1_t sign, negmask;

            sign = __riscv_vsrl_vx_u32m1(v00, 31, vl);
            negmask = __riscv_vsub_vv_u32m1(vzero, sign, vl);
            v00 = __riscv_vsub_vv_u32m1(__riscv_vxor_vv_u32m1(v00, negmask, vl), negmask, vl);

            sign = __riscv_vsrl_vx_u32m1(v01, 31, vl);
            negmask = __riscv_vsub_vv_u32m1(vzero, sign, vl);
            v01 = __riscv_vsub_vv_u32m1(__riscv_vxor_vv_u32m1(v01, negmask, vl), negmask, vl);

            sign = __riscv_vsrl_vx_u32m1(v02, 31, vl);
            negmask = __riscv_vsub_vv_u32m1(vzero, sign, vl);
            v02 = __riscv_vsub_vv_u32m1(__riscv_vxor_vv_u32m1(v02, negmask, vl), negmask, vl);

            sign = __riscv_vsrl_vx_u32m1(v10, 31, vl);
            negmask = __riscv_vsub_vv_u32m1(vzero, sign, vl);
            v10 = __riscv_vsub_vv_u32m1(__riscv_vxor_vv_u32m1(v10, negmask, vl), negmask, vl);

            sign = __riscv_vsrl_vx_u32m1(v11, 31, vl);
            negmask = __riscv_vsub_vv_u32m1(vzero, sign, vl);
            v11 = __riscv_vsub_vv_u32m1(__riscv_vxor_vv_u32m1(v11, negmask, vl), negmask, vl);

            sign = __riscv_vsrl_vx_u32m1(v12, 31, vl);
            negmask = __riscv_vsub_vv_u32m1(vzero, sign, vl);
            v12 = __riscv_vsub_vv_u32m1(__riscv_vxor_vv_u32m1(v12, negmask, vl), negmask, vl);

            sign = __riscv_vsrl_vx_u32m1(v20, 31, vl);
            negmask = __riscv_vsub_vv_u32m1(vzero, sign, vl);
            v20 = __riscv_vsub_vv_u32m1(__riscv_vxor_vv_u32m1(v20, negmask, vl), negmask, vl);

            sign = __riscv_vsrl_vx_u32m1(v21, 31, vl);
            negmask = __riscv_vsub_vv_u32m1(vzero, sign, vl);
            v21 = __riscv_vsub_vv_u32m1(__riscv_vxor_vv_u32m1(v21, negmask, vl), negmask, vl);

            sign = __riscv_vsrl_vx_u32m1(v22, 31, vl);
            negmask = __riscv_vsub_vv_u32m1(vzero, sign, vl);
            v22 = __riscv_vsub_vv_u32m1(__riscv_vxor_vv_u32m1(v22, negmask, vl), negmask, vl);

            vuint32m1_t a, b;
            vbool32_t m;
            vuint32m1_t r;

            a = vG; b = v00;
            m = __riscv_vmsne_vx_u32m1_b32(b, 0u, vl);
            while (__riscv_vcpop_m_b32(m, vl) != 0) {
                r = __riscv_vremu_vv_u32m1_m(m, a, b, vl);
                a = __riscv_vmerge_vvm_u32m1(a, b, m, vl);
                b = __riscv_vmerge_vvm_u32m1(b, r, m, vl);
                m = __riscv_vmsne_vx_u32m1_b32(b, 0u, vl);
            }
            vG = a;

            a = vG; b = v01;
            m = __riscv_vmsne_vx_u32m1_b32(b, 0u, vl);
            while (__riscv_vcpop_m_b32(m, vl) != 0) {
                r = __riscv_vremu_vv_u32m1_m(m, a, b, vl);
                a = __riscv_vmerge_vvm_u32m1(a, b, m, vl);
                b = __riscv_vmerge_vvm_u32m1(b, r, m, vl);
                m = __riscv_vmsne_vx_u32m1_b32(b, 0u, vl);
            }
            vG = a;

            a = vG; b = v02;
            m = __riscv_vmsne_vx_u32m1_b32(b, 0u, vl);
            while (__riscv_vcpop_m_b32(m, vl) != 0) {
                r = __riscv_vremu_vv_u32m1_m(m, a, b, vl);
                a = __riscv_vmerge_vvm_u32m1(a, b, m, vl);
                b = __riscv_vmerge_vvm_u32m1(b, r, m, vl);
                m = __riscv_vmsne_vx_u32m1_b32(b, 0u, vl);
            }
            vG = a;

            a = vG; b = v10;
            m = __riscv_vmsne_vx_u32m1_b32(b, 0u, vl);
            while (__riscv_vcpop_m_b32(m, vl) != 0) {
                r = __riscv_vremu_vv_u32m1_m(m, a, b, vl);
                a = __riscv_vmerge_vvm_u32m1(a, b, m, vl);
                b = __riscv_vmerge_vvm_u32m1(b, r, m, vl);
                m = __riscv_vmsne_vx_u32m1_b32(b, 0u, vl);
            }
            vG = a;

            a = vG; b = v11;
            m = __riscv_vmsne_vx_u32m1_b32(b, 0u, vl);
            while (__riscv_vcpop_m_b32(m, vl) != 0) {
                r = __riscv_vremu_vv_u32m1_m(m, a, b, vl);
                a = __riscv_vmerge_vvm_u32m1(a, b, m, vl);
                b = __riscv_vmerge_vvm_u32m1(b, r, m, vl);
                m = __riscv_vmsne_vx_u32m1_b32(b, 0u, vl);
            }
            vG = a;

            a = vG; b = v12;
            m = __riscv_vmsne_vx_u32m1_b32(b, 0u, vl);
            while (__riscv_vcpop_m_b32(m, vl) != 0) {
                r = __riscv_vremu_vv_u32m1_m(m, a, b, vl);
                a = __riscv_vmerge_vvm_u32m1(a, b, m, vl);
                b = __riscv_vmerge_vvm_u32m1(b, r, m, vl);
                m = __riscv_vmsne_vx_u32m1_b32(b, 0u, vl);
            }
            vG = a;

            a = vG; b = v20;
            m = __riscv_vmsne_vx_u32m1_b32(b, 0u, vl);
            while (__riscv_vcpop_m_b32(m, vl) != 0) {
                r = __riscv_vremu_vv_u32m1_m(m, a, b, vl);
                a = __riscv_vmerge_vvm_u32m1(a, b, m, vl);
                b = __riscv_vmerge_vvm_u32m1(b, r, m, vl);
                m = __riscv_vmsne_vx_u32m1_b32(b, 0u, vl);
            }
            vG = a;

            a = vG; b = v21;
            m = __riscv_vmsne_vx_u32m1_b32(b, 0u, vl);
            while (__riscv_vcpop_m_b32(m, vl) != 0) {
                r = __riscv_vremu_vv_u32m1_m(m, a, b, vl);
                a = __riscv_vmerge_vvm_u32m1(a, b, m, vl);
                b = __riscv_vmerge_vvm_u32m1(b, r, m, vl);
                m = __riscv_vmsne_vx_u32m1_b32(b, 0u, vl);
            }
            vG = a;

            a = vG; b = v22;
            m = __riscv_vmsne_vx_u32m1_b32(b, 0u, vl);
            while (__riscv_vcpop_m_b32(m, vl) != 0) {
                r = __riscv_vremu_vv_u32m1_m(m, a, b, vl);
                a = __riscv_vmerge_vvm_u32m1(a, b, m, vl);
                b = __riscv_vmerge_vvm_u32m1(b, r, m, vl);
                m = __riscv_vmsne_vx_u32m1_b32(b, 0u, vl);
            }
            vG = a;

            __riscv_vse32_v_u32m1((uint32_t *)(out_row + (c - 1)), vG, vl);

            c += (int)vl;
        }
    }

    return out_rows * out_cols;
}
