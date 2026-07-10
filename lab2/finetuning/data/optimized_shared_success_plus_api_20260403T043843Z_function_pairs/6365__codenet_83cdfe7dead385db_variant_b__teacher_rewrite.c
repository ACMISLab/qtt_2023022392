/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6365
 * Dataset record id: teacher::codenet_83cdfe7dead385db_variant_b::skeleton_first_v1
 * sample_id: codenet_83cdfe7dead385db_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int matrix_neighbor_fusion(const int *src, int *dst, int rows, int cols, int stride) {
    int total = 0;

    for (int br = 0; br < rows; br += 2) {
        for (int bc = 0; bc < cols; bc += 2) {
            int r_end = br + 2;
            int c_end = bc + 2;
            if (r_end > rows) r_end = rows;
            if (c_end > cols) c_end = cols;

            for (int r = br; r < r_end; ++r) {
                const int *srow = src + r * stride;
                int *drow = dst + r * stride;

                for (int c = bc; c < c_end; ++c) {
                    int center = srow[c];
                    int value = center;

                    if (c + 1 < cols) {
                        int right = srow[c + 1];
                        if (right > center) {
                            value -= center;
                        } else {
                            value += right;
                        }
                    }

                    if (r + 1 < rows) {
                        int down = src[(r + 1) * stride + c];
                        if (down > center) {
                            value -= center;
                        } else {
                            value += down;
                        }
                    }

                    if (c > 0) {
                        value += srow[c - 1] / 2;
                    }
                    if (r > 0) {
                        value += src[(r - 1) * stride + c] / 2;
                    }

                    drow[c] = value;
                    total += value;
                }
            }
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int matrix_neighbor_fusion(const int *src, int *dst, int rows, int cols, int stride)
{
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    const size_t vlmax = __riscv_vsetvl_e32m1(2);
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    const vbool32_t m_vid_nonzero = __riscv_vmsne_vx_u32m1_b32(vid, 0, vlmax);

    const vint64m1_t vzero64_1 = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    for (int br = 0; br < rows; br += 2) {
        for (int bc = 0; bc < cols; bc += 2) {
            int r_end = br + 2;
            int c_end = bc + 2;
            if (r_end > rows) {
                r_end = rows;
            }
            if (c_end > cols) {
                c_end = cols;
            }

            const int span = c_end - bc;
            const vbool32_t m_active = __riscv_vmsltu_vx_u32m1_b32(vid, (unsigned)span, vlmax);

            vbool32_t m_right =
                __riscv_vmsltu_vx_u32m1_b32(vid, (unsigned)(cols - bc - 1), vlmax);
            m_right = __riscv_vmand_mm_b32(m_right, m_active, vlmax);

            for (int r = br; r < r_end; ++r) {
                const int32_t *srow =
                    (const int32_t *)(src + (ptrdiff_t)r * (ptrdiff_t)stride);
                int32_t *drow =
                    (int32_t *)(dst + (ptrdiff_t)r * (ptrdiff_t)stride);

                const vint32m1_t vcenter = __riscv_vle32_v_i32m1_m(m_active, srow + bc, vlmax);
                vint32m1_t vval = vcenter;

                if (__riscv_vcpop_m_b32(m_right, vlmax) != 0) {
                    const vint32m1_t vright = __riscv_vle32_v_i32m1_m(m_right, srow + bc + 1, vlmax);
                    vbool32_t m_rg = __riscv_vmsgt_vv_i32m1_b32(vright, vcenter, vlmax);
                    m_rg = __riscv_vmand_mm_b32(m_right, m_rg, vlmax);

                    const vbool32_t m_rle =
                        __riscv_vmand_mm_b32(m_right, __riscv_vmnot_m_b32(m_rg, vlmax), vlmax);
                    vval = __riscv_vadd_vv_i32m1_m(m_rle, vval, vright, vlmax);
                    vval = __riscv_vsub_vv_i32m1_m(m_rg, vval, vcenter, vlmax);
                }

                if (r + 1 < rows) {
                    const int32_t *srow_down =
                        (const int32_t *)(src + (ptrdiff_t)(r + 1) * (ptrdiff_t)stride);
                    const vint32m1_t vdown =
                        __riscv_vle32_v_i32m1_m(m_active, srow_down + bc, vlmax);
                    vbool32_t m_dgt = __riscv_vmsgt_vv_i32m1_b32(vdown, vcenter, vlmax);
                    m_dgt = __riscv_vmand_mm_b32(m_active, m_dgt, vlmax);

                    const vbool32_t m_dle =
                        __riscv_vmand_mm_b32(m_active, __riscv_vmnot_m_b32(m_dgt, vlmax), vlmax);
                    vval = __riscv_vadd_vv_i32m1_m(m_dle, vval, vdown, vlmax);
                    vval = __riscv_vsub_vv_i32m1_m(m_dgt, vval, vcenter, vlmax);
                }

                {
                    const int32_t prev_left = (bc > 0) ? srow[bc - 1] : 0;
                    const vint32m1_t vleft = __riscv_vslide1up_vx_i32m1(vcenter, prev_left, vlmax);
                    const vint32m1_t vleft_half = __riscv_vdiv_vx_i32m1(vleft, 2, vlmax);

                    vbool32_t m_left = m_active;
                    if (bc == 0) {
                        m_left = __riscv_vmand_mm_b32(m_left, m_vid_nonzero, vlmax);
                    }
                    vval = __riscv_vadd_vv_i32m1_m(m_left, vval, vleft_half, vlmax);
                }

                if (r > 0) {
                    const int32_t *srow_up =
                        (const int32_t *)(src + (ptrdiff_t)(r - 1) * (ptrdiff_t)stride);
                    const vint32m1_t vup = __riscv_vle32_v_i32m1_m(m_active, srow_up + bc, vlmax);
                    const vint32m1_t vup_half = __riscv_vdiv_vx_i32m1(vup, 2, vlmax);
                    vval = __riscv_vadd_vv_i32m1_m(m_active, vval, vup_half, vlmax);
                }

                __riscv_vse32_v_i32m1_m(m_active, drow + bc, vval, vlmax);

                const vint64m2_t vval64 = __riscv_vsext_vf2_i64m2(vval, vlmax);
                vacc = __riscv_vadd_vv_i64m2_m(m_active, vacc, vval64, vlmax);
            }
        }
    }

    const vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero64_1, vlmax);
    return (int)__riscv_vmv_x_s_i64m1_i64(vred);
}
