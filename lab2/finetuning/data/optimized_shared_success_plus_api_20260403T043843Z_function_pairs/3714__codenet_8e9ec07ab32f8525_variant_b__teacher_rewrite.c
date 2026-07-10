/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3714
 * Dataset record id: teacher::codenet_8e9ec07ab32f8525_variant_b::grounded_direct_v1
 * sample_id: codenet_8e9ec07ab32f8525_variant_b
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
int build_block_lcm_map(const int *src, int rows, int cols, int src_stride, int *dst, int dst_stride)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || src_stride < cols || dst_stride < cols) {
        return 0;
    }

    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            dst[r * dst_stride + c] = 0;
            c++;
        }
        r++;
    }

    int total = 0;
    r = 0;
    while (r < rows - 1) {
        int c = 0;
        while (c < cols - 1) {
            int d1 = src[r * src_stride + c] + src[(r + 1) * src_stride + (c + 1)];
            int d2 = src[r * src_stride + (c + 1)] + src[(r + 1) * src_stride + c];

            int a = d1 < 0 ? -d1 : d1;
            int b = d2 < 0 ? -d2 : d2;
            if (a < b) {
                int t = a;
                a = b;
                b = t;
            }

            int g;
            if (b == 0) {
                g = (a == 0) ? 1 : a;
            } else {
                while (b != 0) {
                    int t = a % b;
                    a = b;
                    b = t;
                }
                g = (a == 0) ? 1 : a;
            }

            int lcm = (d1 / g) * d2;
            dst[r * dst_stride + c] = lcm;
            total += lcm;
            c++;
        }
        r++;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_block_lcm_map(const int *src, int rows, int cols, int src_stride, int *dst, int dst_stride)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || src_stride < cols || dst_stride < cols) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        int c = 0;
        int *drow = dst + (ptrdiff_t)r * (ptrdiff_t)dst_stride;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(drow + c), vzero, vl);
            c += (int)vl;
        }
    }

    if (rows < 2 || cols < 2) {
        return 0;
    }

    const int inner_cols = cols - 1;
    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)inner_cols);
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    vint32m1_t vtotal = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int r = 0; r < rows - 1; ++r) {
        const int *row0 = src + (ptrdiff_t)r * (ptrdiff_t)src_stride;
        const int *row1 = src + (ptrdiff_t)(r + 1) * (ptrdiff_t)src_stride;
        int *drow = dst + (ptrdiff_t)r * (ptrdiff_t)dst_stride;

        for (int c = 0; c < inner_cols; c += (int)vlmax) {
            const int rem = inner_cols - c;
            const vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)rem, vlmax);
            const vbool32_t m_not = __riscv_vmnot_m_b32(m, vlmax);

            vint32m1_t v00 = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(row0 + c), vlmax);
            vint32m1_t v01 = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(row0 + c + 1), vlmax);
            vint32m1_t v10 = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(row1 + c), vlmax);
            vint32m1_t v11 = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(row1 + c + 1), vlmax);

            v00 = __riscv_vmerge_vxm_i32m1(v00, 0, m_not, vlmax);
            v01 = __riscv_vmerge_vxm_i32m1(v01, 0, m_not, vlmax);
            v10 = __riscv_vmerge_vxm_i32m1(v10, 0, m_not, vlmax);
            v11 = __riscv_vmerge_vxm_i32m1(v11, 0, m_not, vlmax);

            vint32m1_t d1 = __riscv_vadd_vv_i32m1(v00, v11, vlmax);
            vint32m1_t d2 = __riscv_vadd_vv_i32m1(v01, v10, vlmax);

            vbool32_t d1_neg = __riscv_vmslt_vx_i32m1_b32(d1, 0, vlmax);
            vbool32_t d2_neg = __riscv_vmslt_vx_i32m1_b32(d2, 0, vlmax);
            vuint32m1_t ud1 = __riscv_vreinterpret_v_i32m1_u32m1(d1);
            vuint32m1_t ud2 = __riscv_vreinterpret_v_i32m1_u32m1(d2);
            vuint32m1_t ud1_neg = __riscv_vrsub_vx_u32m1(ud1, 0, vlmax);
            vuint32m1_t ud2_neg = __riscv_vrsub_vx_u32m1(ud2, 0, vlmax);

            vuint32m1_t a = __riscv_vmerge_vvm_u32m1(ud1, ud1_neg, d1_neg, vlmax);
            vuint32m1_t b = __riscv_vmerge_vvm_u32m1(ud2, ud2_neg, d2_neg, vlmax);

            for (;;) {
                vbool32_t a_nz = __riscv_vmsne_vx_u32m1_b32(a, 0, vlmax);
                vbool32_t b_nz = __riscv_vmsne_vx_u32m1_b32(b, 0, vlmax);
                vbool32_t active = __riscv_vmand_mm_b32(a_nz, b_nz, vlmax);
                if (__riscv_vfirst_m_b32(active, vlmax) < 0) {
                    break;
                }

                vbool32_t a_gt_b = __riscv_vmsgtu_vv_u32m1_b32(a, b, vlmax);
                vbool32_t do_a = __riscv_vmand_mm_b32(active, a_gt_b, vlmax);
                vbool32_t do_b = __riscv_vmand_mm_b32(active, __riscv_vmnot_m_b32(a_gt_b, vlmax), vlmax);
                a = __riscv_vremu_vv_u32m1_m(do_a, a, b, vlmax);
                b = __riscv_vremu_vv_u32m1_m(do_b, b, a, vlmax);
            }

            vuint32m1_t g_u32 = __riscv_vadd_vv_u32m1(a, b, vlmax);
            vbool32_t g_zero = __riscv_vmseq_vx_u32m1_b32(g_u32, 0, vlmax);
            g_u32 = __riscv_vmerge_vxm_u32m1(g_u32, 1u, g_zero, vlmax);

            vint64m2_t d1_64 = __riscv_vsext_vf2_i64m2(d1, vlmax);
            vuint64m2_t g64u = __riscv_vzext_vf2_u64m2(g_u32, vlmax);
            vint64m2_t g64 = __riscv_vreinterpret_v_u64m2_i64m2(g64u);
            vint64m2_t q64 = __riscv_vdiv_vv_i64m2(d1_64, g64, vlmax);
            vint32m1_t q32 = __riscv_vnsra_wx_i32m1(q64, 0, vlmax);

            vint32m1_t vlcm = __riscv_vmul_vv_i32m1(q32, d2, vlmax);
            vlcm = __riscv_vmerge_vxm_i32m1(vlcm, 0, m_not, vlmax);

            __riscv_vse32_v_i32m1_m(m, (int32_t *)(drow + c), vlcm, vlmax);
            vtotal = __riscv_vadd_vv_i32m1(vtotal, vlcm, vlmax);
        }
    }

    vint32m1_t init = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vtotal, init, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(red);
}
