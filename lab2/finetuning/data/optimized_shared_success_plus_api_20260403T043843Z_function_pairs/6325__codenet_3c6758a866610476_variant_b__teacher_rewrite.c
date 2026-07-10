/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6325
 * Dataset record id: teacher::codenet_3c6758a866610476_variant_b::skeleton_first_v1
 * sample_id: codenet_3c6758a866610476_variant_b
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
void neighborhood_gcd_accumulate(const int *matrix, int *output, int rows, int cols, int stride) {
    int i = 0;
    while (i < rows) {
        int j = 0;
        while (j < cols) {
            int center = matrix[i * stride + j];
            int acc = 0;

            int di = -1;
            while (di <= 1) {
                int dj = -1;
                while (dj <= 1) {
                    if (!(di == 0 && dj == 0)) {
                        int ni = i + di;
                        int nj = j + dj;
                        if (ni >= 0 && ni < rows && nj >= 0 && nj < cols) {
                            int a = center;
                            int b = matrix[ni * stride + nj];

                            if (a < 0) a = -a;
                            if (b < 0) b = -b;
                            if (a < b) {
                                int t = a;
                                a = b;
                                b = t;
                            }

                            while (b != 0) {
                                int r = a % b;
                                a = b;
                                b = r;
                            }

                            acc += a;
                        }
                    }
                    dj++;
                }
                di++;
            }

            output[i * stride + j] = acc;
            j++;
        }
        i++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void neighborhood_gcd_accumulate(const int *matrix, int *output, int rows, int cols, int stride)
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    for (int i = 0; i < rows; ++i) {
        const int32_t *row_mid = (const int32_t *)(matrix + (ptrdiff_t)i * (ptrdiff_t)stride);
        int32_t *out_row = (int32_t *)(output + (ptrdiff_t)i * (ptrdiff_t)stride);

        const int32_t *row_up =
            (i > 0) ? (const int32_t *)(matrix + (ptrdiff_t)(i - 1) * (ptrdiff_t)stride) : (const int32_t *)0;
        const int32_t *row_dn =
            (i + 1 < rows) ? (const int32_t *)(matrix + (ptrdiff_t)(i + 1) * (ptrdiff_t)stride) : (const int32_t *)0;

        for (int j = 0; j < cols; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - j));
            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);

            vuint32m1_t vcol = __riscv_vadd_vx_u32m1(vid, (uint32_t)j, vl);
            vuint32m1_t vcol_bytes = __riscv_vmul_vx_u32m1(vcol, 4u, vl);
            vuint32m1_t vbytes_left = __riscv_vsub_vx_u32m1(vcol_bytes, 4u, vl);
            vuint32m1_t vbytes_right = __riscv_vadd_vx_u32m1(vcol_bytes, 4u, vl);

            vbool32_t m_left = __riscv_vmsgtu_vx_u32m1_b32(vcol, 0u, vl);
            vbool32_t m_right = __riscv_vmsltu_vx_u32m1_b32(vcol, (unsigned)(cols - 1), vl);

            vint32m1_t vcenter = __riscv_vle32_v_i32m1(row_mid + j, vl);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vbool32_t m_all = __riscv_vmseq_vv_i32m1_b32(vzero, vzero, vl);

            vint32m1_t vcenter_neg = __riscv_vsub_vv_i32m1(vzero, vcenter, vl);
            vint32m1_t vcenter_abs = __riscv_vmax_vv_i32m1(vcenter, vcenter_neg, vl);

            vint32m1_t vacc = vzero;

            if (row_up) {
                {
                    vbool32_t m_valid = m_left;
                    vint32m1_t vnb = __riscv_vluxei32_v_i32m1_m(m_valid, row_up, vbytes_left, vl);
                    vint32m1_t vnb_neg = __riscv_vsub_vv_i32m1(vzero, vnb, vl);
                    vint32m1_t vnb_abs = __riscv_vmax_vv_i32m1(vnb, vnb_neg, vl);

                    vint32m1_t a = __riscv_vmerge_vvm_i32m1(vzero, vcenter_abs, m_valid, vl);
                    vint32m1_t b = __riscv_vmerge_vvm_i32m1(vzero, vnb_abs, m_valid, vl);

                    vbool32_t m_swap = __riscv_vmslt_vv_i32m1_b32(a, b, vl);
                    vint32m1_t aa = __riscv_vmerge_vvm_i32m1(a, b, m_swap, vl);
                    vint32m1_t bb = __riscv_vmerge_vvm_i32m1(b, a, m_swap, vl);

                    vbool32_t m_bnz = __riscv_vmsne_vx_i32m1_b32(bb, 0, vl);
                    while (__riscv_vcpop_m_b32(m_bnz, vl)) {
                        vint32m1_t r = __riscv_vrem_vv_i32m1_m(m_bnz, aa, bb, vl);
                        aa = __riscv_vmerge_vvm_i32m1(aa, bb, m_bnz, vl);
                        bb = __riscv_vmerge_vvm_i32m1(bb, r, m_bnz, vl);
                        m_bnz = __riscv_vmsne_vx_i32m1_b32(bb, 0, vl);
                    }

                    vacc = __riscv_vadd_vv_i32m1(vacc, aa, vl);
                }

                {
                    vbool32_t m_valid = m_all;
                    vint32m1_t vnb = __riscv_vle32_v_i32m1(row_up + j, vl);
                    vint32m1_t vnb_neg = __riscv_vsub_vv_i32m1(vzero, vnb, vl);
                    vint32m1_t vnb_abs = __riscv_vmax_vv_i32m1(vnb, vnb_neg, vl);

                    vint32m1_t a = __riscv_vmerge_vvm_i32m1(vzero, vcenter_abs, m_valid, vl);
                    vint32m1_t b = __riscv_vmerge_vvm_i32m1(vzero, vnb_abs, m_valid, vl);

                    vbool32_t m_swap = __riscv_vmslt_vv_i32m1_b32(a, b, vl);
                    vint32m1_t aa = __riscv_vmerge_vvm_i32m1(a, b, m_swap, vl);
                    vint32m1_t bb = __riscv_vmerge_vvm_i32m1(b, a, m_swap, vl);

                    vbool32_t m_bnz = __riscv_vmsne_vx_i32m1_b32(bb, 0, vl);
                    while (__riscv_vcpop_m_b32(m_bnz, vl)) {
                        vint32m1_t r = __riscv_vrem_vv_i32m1_m(m_bnz, aa, bb, vl);
                        aa = __riscv_vmerge_vvm_i32m1(aa, bb, m_bnz, vl);
                        bb = __riscv_vmerge_vvm_i32m1(bb, r, m_bnz, vl);
                        m_bnz = __riscv_vmsne_vx_i32m1_b32(bb, 0, vl);
                    }

                    vacc = __riscv_vadd_vv_i32m1(vacc, aa, vl);
                }

                {
                    vbool32_t m_valid = m_right;
                    vint32m1_t vnb = __riscv_vluxei32_v_i32m1_m(m_valid, row_up, vbytes_right, vl);
                    vint32m1_t vnb_neg = __riscv_vsub_vv_i32m1(vzero, vnb, vl);
                    vint32m1_t vnb_abs = __riscv_vmax_vv_i32m1(vnb, vnb_neg, vl);

                    vint32m1_t a = __riscv_vmerge_vvm_i32m1(vzero, vcenter_abs, m_valid, vl);
                    vint32m1_t b = __riscv_vmerge_vvm_i32m1(vzero, vnb_abs, m_valid, vl);

                    vbool32_t m_swap = __riscv_vmslt_vv_i32m1_b32(a, b, vl);
                    vint32m1_t aa = __riscv_vmerge_vvm_i32m1(a, b, m_swap, vl);
                    vint32m1_t bb = __riscv_vmerge_vvm_i32m1(b, a, m_swap, vl);

                    vbool32_t m_bnz = __riscv_vmsne_vx_i32m1_b32(bb, 0, vl);
                    while (__riscv_vcpop_m_b32(m_bnz, vl)) {
                        vint32m1_t r = __riscv_vrem_vv_i32m1_m(m_bnz, aa, bb, vl);
                        aa = __riscv_vmerge_vvm_i32m1(aa, bb, m_bnz, vl);
                        bb = __riscv_vmerge_vvm_i32m1(bb, r, m_bnz, vl);
                        m_bnz = __riscv_vmsne_vx_i32m1_b32(bb, 0, vl);
                    }

                    vacc = __riscv_vadd_vv_i32m1(vacc, aa, vl);
                }
            }

            {
                vbool32_t m_valid = m_left;
                vint32m1_t vnb = __riscv_vluxei32_v_i32m1_m(m_valid, row_mid, vbytes_left, vl);
                vint32m1_t vnb_neg = __riscv_vsub_vv_i32m1(vzero, vnb, vl);
                vint32m1_t vnb_abs = __riscv_vmax_vv_i32m1(vnb, vnb_neg, vl);

                vint32m1_t a = __riscv_vmerge_vvm_i32m1(vzero, vcenter_abs, m_valid, vl);
                vint32m1_t b = __riscv_vmerge_vvm_i32m1(vzero, vnb_abs, m_valid, vl);

                vbool32_t m_swap = __riscv_vmslt_vv_i32m1_b32(a, b, vl);
                vint32m1_t aa = __riscv_vmerge_vvm_i32m1(a, b, m_swap, vl);
                vint32m1_t bb = __riscv_vmerge_vvm_i32m1(b, a, m_swap, vl);

                vbool32_t m_bnz = __riscv_vmsne_vx_i32m1_b32(bb, 0, vl);
                while (__riscv_vcpop_m_b32(m_bnz, vl)) {
                    vint32m1_t r = __riscv_vrem_vv_i32m1_m(m_bnz, aa, bb, vl);
                    aa = __riscv_vmerge_vvm_i32m1(aa, bb, m_bnz, vl);
                    bb = __riscv_vmerge_vvm_i32m1(bb, r, m_bnz, vl);
                    m_bnz = __riscv_vmsne_vx_i32m1_b32(bb, 0, vl);
                }

                vacc = __riscv_vadd_vv_i32m1(vacc, aa, vl);
            }

            {
                vbool32_t m_valid = m_right;
                vint32m1_t vnb = __riscv_vluxei32_v_i32m1_m(m_valid, row_mid, vbytes_right, vl);
                vint32m1_t vnb_neg = __riscv_vsub_vv_i32m1(vzero, vnb, vl);
                vint32m1_t vnb_abs = __riscv_vmax_vv_i32m1(vnb, vnb_neg, vl);

                vint32m1_t a = __riscv_vmerge_vvm_i32m1(vzero, vcenter_abs, m_valid, vl);
                vint32m1_t b = __riscv_vmerge_vvm_i32m1(vzero, vnb_abs, m_valid, vl);

                vbool32_t m_swap = __riscv_vmslt_vv_i32m1_b32(a, b, vl);
                vint32m1_t aa = __riscv_vmerge_vvm_i32m1(a, b, m_swap, vl);
                vint32m1_t bb = __riscv_vmerge_vvm_i32m1(b, a, m_swap, vl);

                vbool32_t m_bnz = __riscv_vmsne_vx_i32m1_b32(bb, 0, vl);
                while (__riscv_vcpop_m_b32(m_bnz, vl)) {
                    vint32m1_t r = __riscv_vrem_vv_i32m1_m(m_bnz, aa, bb, vl);
                    aa = __riscv_vmerge_vvm_i32m1(aa, bb, m_bnz, vl);
                    bb = __riscv_vmerge_vvm_i32m1(bb, r, m_bnz, vl);
                    m_bnz = __riscv_vmsne_vx_i32m1_b32(bb, 0, vl);
                }

                vacc = __riscv_vadd_vv_i32m1(vacc, aa, vl);
            }

            if (row_dn) {
                {
                    vbool32_t m_valid = m_left;
                    vint32m1_t vnb = __riscv_vluxei32_v_i32m1_m(m_valid, row_dn, vbytes_left, vl);
                    vint32m1_t vnb_neg = __riscv_vsub_vv_i32m1(vzero, vnb, vl);
                    vint32m1_t vnb_abs = __riscv_vmax_vv_i32m1(vnb, vnb_neg, vl);

                    vint32m1_t a = __riscv_vmerge_vvm_i32m1(vzero, vcenter_abs, m_valid, vl);
                    vint32m1_t b = __riscv_vmerge_vvm_i32m1(vzero, vnb_abs, m_valid, vl);

                    vbool32_t m_swap = __riscv_vmslt_vv_i32m1_b32(a, b, vl);
                    vint32m1_t aa = __riscv_vmerge_vvm_i32m1(a, b, m_swap, vl);
                    vint32m1_t bb = __riscv_vmerge_vvm_i32m1(b, a, m_swap, vl);

                    vbool32_t m_bnz = __riscv_vmsne_vx_i32m1_b32(bb, 0, vl);
                    while (__riscv_vcpop_m_b32(m_bnz, vl)) {
                        vint32m1_t r = __riscv_vrem_vv_i32m1_m(m_bnz, aa, bb, vl);
                        aa = __riscv_vmerge_vvm_i32m1(aa, bb, m_bnz, vl);
                        bb = __riscv_vmerge_vvm_i32m1(bb, r, m_bnz, vl);
                        m_bnz = __riscv_vmsne_vx_i32m1_b32(bb, 0, vl);
                    }

                    vacc = __riscv_vadd_vv_i32m1(vacc, aa, vl);
                }

                {
                    vbool32_t m_valid = m_all;
                    vint32m1_t vnb = __riscv_vle32_v_i32m1(row_dn + j, vl);
                    vint32m1_t vnb_neg = __riscv_vsub_vv_i32m1(vzero, vnb, vl);
                    vint32m1_t vnb_abs = __riscv_vmax_vv_i32m1(vnb, vnb_neg, vl);

                    vint32m1_t a = __riscv_vmerge_vvm_i32m1(vzero, vcenter_abs, m_valid, vl);
                    vint32m1_t b = __riscv_vmerge_vvm_i32m1(vzero, vnb_abs, m_valid, vl);

                    vbool32_t m_swap = __riscv_vmslt_vv_i32m1_b32(a, b, vl);
                    vint32m1_t aa = __riscv_vmerge_vvm_i32m1(a, b, m_swap, vl);
                    vint32m1_t bb = __riscv_vmerge_vvm_i32m1(b, a, m_swap, vl);

                    vbool32_t m_bnz = __riscv_vmsne_vx_i32m1_b32(bb, 0, vl);
                    while (__riscv_vcpop_m_b32(m_bnz, vl)) {
                        vint32m1_t r = __riscv_vrem_vv_i32m1_m(m_bnz, aa, bb, vl);
                        aa = __riscv_vmerge_vvm_i32m1(aa, bb, m_bnz, vl);
                        bb = __riscv_vmerge_vvm_i32m1(bb, r, m_bnz, vl);
                        m_bnz = __riscv_vmsne_vx_i32m1_b32(bb, 0, vl);
                    }

                    vacc = __riscv_vadd_vv_i32m1(vacc, aa, vl);
                }

                {
                    vbool32_t m_valid = m_right;
                    vint32m1_t vnb = __riscv_vluxei32_v_i32m1_m(m_valid, row_dn, vbytes_right, vl);
                    vint32m1_t vnb_neg = __riscv_vsub_vv_i32m1(vzero, vnb, vl);
                    vint32m1_t vnb_abs = __riscv_vmax_vv_i32m1(vnb, vnb_neg, vl);

                    vint32m1_t a = __riscv_vmerge_vvm_i32m1(vzero, vcenter_abs, m_valid, vl);
                    vint32m1_t b = __riscv_vmerge_vvm_i32m1(vzero, vnb_abs, m_valid, vl);

                    vbool32_t m_swap = __riscv_vmslt_vv_i32m1_b32(a, b, vl);
                    vint32m1_t aa = __riscv_vmerge_vvm_i32m1(a, b, m_swap, vl);
                    vint32m1_t bb = __riscv_vmerge_vvm_i32m1(b, a, m_swap, vl);

                    vbool32_t m_bnz = __riscv_vmsne_vx_i32m1_b32(bb, 0, vl);
                    while (__riscv_vcpop_m_b32(m_bnz, vl)) {
                        vint32m1_t r = __riscv_vrem_vv_i32m1_m(m_bnz, aa, bb, vl);
                        aa = __riscv_vmerge_vvm_i32m1(aa, bb, m_bnz, vl);
                        bb = __riscv_vmerge_vvm_i32m1(bb, r, m_bnz, vl);
                        m_bnz = __riscv_vmsne_vx_i32m1_b32(bb, 0, vl);
                    }

                    vacc = __riscv_vadd_vv_i32m1(vacc, aa, vl);
                }
            }

            __riscv_vse32_v_i32m1(out_row + j, vacc, vl);
            j += (int)vl;
        }
    }
}
