/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2456
 * Dataset record id: teacher::codenet_5925b2a6f1e7ce32_variant_b::grounded_direct_v1
 * sample_id: codenet_5925b2a6f1e7ce32_variant_b
 * split: train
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
void normalize_matrix_blocks_by_gcd(unsigned long *matrix, int rows, int cols, int stride) {
    if (matrix == 0 || rows <= 0 || cols <= 0 || stride < cols) {
        return;
    }

    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int r_last = (r + 1 < rows) ? (r + 1) : r;
            int c_last = (c + 1 < cols) ? (c + 1) : c;

            unsigned long g = 0;
            int rr = r;
            while (rr <= r_last) {
                int cc = c;
                while (cc <= c_last) {
                    unsigned long x = matrix[rr * stride + cc];
                    if (x != 0UL) {
                        if (g == 0UL) {
                            g = x;
                        } else {
                            unsigned long u = g;
                            unsigned long v = x;
                            while (u != v) {
                                if (u > v) {
                                    u -= v;
                                } else {
                                    v -= u;
                                }
                            }
                            g = u;
                        }
                    }
                    cc++;
                }
                rr++;
            }

            if (g > 1UL) {
                rr = r;
                while (rr <= r_last) {
                    int cc = c;
                    while (cc <= c_last) {
                        matrix[rr * stride + cc] /= g;
                        cc++;
                    }
                    rr++;
                }
            }

            c += 2;
        }
        r += 2;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void normalize_matrix_blocks_by_gcd(unsigned long *matrix, int rows, int cols,
                                    int stride)
{
    if (matrix == 0 || rows <= 0 || cols <= 0 || stride < cols) return;

    for (int r = 0; r + 1 < rows; r += 2) {
        unsigned long *row0 = matrix + (unsigned long)r * (unsigned long)stride;
        unsigned long *row1 =
            matrix + (unsigned long)(r + 1) * (unsigned long)stride;

        int c = 0;
        while (c + 1 < cols) {
            int blocks = (cols - c) >> 1;
            size_t vl = __riscv_vsetvl_e64m1((size_t)blocks);
            ptrdiff_t bs = (ptrdiff_t)(2 * (int)sizeof(unsigned long));

            uint64_t *p00 = (uint64_t *)(void *)(row0 + c);
            uint64_t *p01 = (uint64_t *)(void *)(row0 + c + 1);
            uint64_t *p10 = (uint64_t *)(void *)(row1 + c);
            uint64_t *p11 = (uint64_t *)(void *)(row1 + c + 1);

            vuint64m1_t v00 = __riscv_vlse64_v_u64m1(p00, bs, vl);
            vuint64m1_t v01 = __riscv_vlse64_v_u64m1(p01, bs, vl);
            vuint64m1_t v10 = __riscv_vlse64_v_u64m1(p10, bs, vl);
            vuint64m1_t v11 = __riscv_vlse64_v_u64m1(p11, bs, vl);

            vuint64m1_t vg = __riscv_vmv_v_x_u64m1(0, vl);

            {
                vbool64_t mv_nz = __riscv_vmsne_vx_u64m1_b64(v00, 0, vl);
                vbool64_t mg_zero = __riscv_vmseq_vx_u64m1_b64(vg, 0, vl);
                vbool64_t m_set = __riscv_vmand_mm_b64(mv_nz, mg_zero, vl);
                vg = __riscv_vmerge_vvm_u64m1(vg, v00, m_set, vl);

                vbool64_t m_gcd =
                    __riscv_vmand_mm_b64(mv_nz, __riscv_vmnot_m_b64(mg_zero, vl),
                                         vl);
                if (__riscv_vcpop_m_b64(m_gcd, vl) != 0) {
                    vuint64m1_t aa = vg;
                    vuint64m1_t bb = v00;
                    while (1) {
                        vbool64_t bb_ne0 =
                            __riscv_vmsne_vx_u64m1_b64(bb, 0, vl);
                        vbool64_t m_active =
                            __riscv_vmand_mm_b64(m_gcd, bb_ne0, vl);
                        if (__riscv_vcpop_m_b64(m_active, vl) == 0) break;
                        vuint64m1_t r =
                            __riscv_vremu_vv_u64m1_m(m_active, aa, bb, vl);
                        aa = __riscv_vmerge_vvm_u64m1(aa, bb, m_active, vl);
                        bb = __riscv_vmerge_vvm_u64m1(bb, r, m_active, vl);
                    }
                    vg = aa;
                }
            }

            {
                vbool64_t mv_nz = __riscv_vmsne_vx_u64m1_b64(v01, 0, vl);
                vbool64_t mg_zero = __riscv_vmseq_vx_u64m1_b64(vg, 0, vl);
                vbool64_t m_set = __riscv_vmand_mm_b64(mv_nz, mg_zero, vl);
                vg = __riscv_vmerge_vvm_u64m1(vg, v01, m_set, vl);

                vbool64_t m_gcd =
                    __riscv_vmand_mm_b64(mv_nz, __riscv_vmnot_m_b64(mg_zero, vl),
                                         vl);
                if (__riscv_vcpop_m_b64(m_gcd, vl) != 0) {
                    vuint64m1_t aa = vg;
                    vuint64m1_t bb = v01;
                    while (1) {
                        vbool64_t bb_ne0 =
                            __riscv_vmsne_vx_u64m1_b64(bb, 0, vl);
                        vbool64_t m_active =
                            __riscv_vmand_mm_b64(m_gcd, bb_ne0, vl);
                        if (__riscv_vcpop_m_b64(m_active, vl) == 0) break;
                        vuint64m1_t r =
                            __riscv_vremu_vv_u64m1_m(m_active, aa, bb, vl);
                        aa = __riscv_vmerge_vvm_u64m1(aa, bb, m_active, vl);
                        bb = __riscv_vmerge_vvm_u64m1(bb, r, m_active, vl);
                    }
                    vg = aa;
                }
            }

            {
                vbool64_t mv_nz = __riscv_vmsne_vx_u64m1_b64(v10, 0, vl);
                vbool64_t mg_zero = __riscv_vmseq_vx_u64m1_b64(vg, 0, vl);
                vbool64_t m_set = __riscv_vmand_mm_b64(mv_nz, mg_zero, vl);
                vg = __riscv_vmerge_vvm_u64m1(vg, v10, m_set, vl);

                vbool64_t m_gcd =
                    __riscv_vmand_mm_b64(mv_nz, __riscv_vmnot_m_b64(mg_zero, vl),
                                         vl);
                if (__riscv_vcpop_m_b64(m_gcd, vl) != 0) {
                    vuint64m1_t aa = vg;
                    vuint64m1_t bb = v10;
                    while (1) {
                        vbool64_t bb_ne0 =
                            __riscv_vmsne_vx_u64m1_b64(bb, 0, vl);
                        vbool64_t m_active =
                            __riscv_vmand_mm_b64(m_gcd, bb_ne0, vl);
                        if (__riscv_vcpop_m_b64(m_active, vl) == 0) break;
                        vuint64m1_t r =
                            __riscv_vremu_vv_u64m1_m(m_active, aa, bb, vl);
                        aa = __riscv_vmerge_vvm_u64m1(aa, bb, m_active, vl);
                        bb = __riscv_vmerge_vvm_u64m1(bb, r, m_active, vl);
                    }
                    vg = aa;
                }
            }

            {
                vbool64_t mv_nz = __riscv_vmsne_vx_u64m1_b64(v11, 0, vl);
                vbool64_t mg_zero = __riscv_vmseq_vx_u64m1_b64(vg, 0, vl);
                vbool64_t m_set = __riscv_vmand_mm_b64(mv_nz, mg_zero, vl);
                vg = __riscv_vmerge_vvm_u64m1(vg, v11, m_set, vl);

                vbool64_t m_gcd =
                    __riscv_vmand_mm_b64(mv_nz, __riscv_vmnot_m_b64(mg_zero, vl),
                                         vl);
                if (__riscv_vcpop_m_b64(m_gcd, vl) != 0) {
                    vuint64m1_t aa = vg;
                    vuint64m1_t bb = v11;
                    while (1) {
                        vbool64_t bb_ne0 =
                            __riscv_vmsne_vx_u64m1_b64(bb, 0, vl);
                        vbool64_t m_active =
                            __riscv_vmand_mm_b64(m_gcd, bb_ne0, vl);
                        if (__riscv_vcpop_m_b64(m_active, vl) == 0) break;
                        vuint64m1_t r =
                            __riscv_vremu_vv_u64m1_m(m_active, aa, bb, vl);
                        aa = __riscv_vmerge_vvm_u64m1(aa, bb, m_active, vl);
                        bb = __riscv_vmerge_vvm_u64m1(bb, r, m_active, vl);
                    }
                    vg = aa;
                }
            }

            vbool64_t m_div = __riscv_vmsgtu_vx_u64m1_b64(vg, 1, vl);
            if (__riscv_vcpop_m_b64(m_div, vl) != 0) {
                vuint64m1_t q00 = __riscv_vdivu_vv_u64m1_m(m_div, v00, vg, vl);
                vuint64m1_t q01 = __riscv_vdivu_vv_u64m1_m(m_div, v01, vg, vl);
                vuint64m1_t q10 = __riscv_vdivu_vv_u64m1_m(m_div, v10, vg, vl);
                vuint64m1_t q11 = __riscv_vdivu_vv_u64m1_m(m_div, v11, vg, vl);

                v00 = __riscv_vmerge_vvm_u64m1(v00, q00, m_div, vl);
                v01 = __riscv_vmerge_vvm_u64m1(v01, q01, m_div, vl);
                v10 = __riscv_vmerge_vvm_u64m1(v10, q10, m_div, vl);
                v11 = __riscv_vmerge_vvm_u64m1(v11, q11, m_div, vl);
            }

            __riscv_vsse64_v_u64m1(p00, bs, v00, vl);
            __riscv_vsse64_v_u64m1(p01, bs, v01, vl);
            __riscv_vsse64_v_u64m1(p10, bs, v10, vl);
            __riscv_vsse64_v_u64m1(p11, bs, v11, vl);

            c += (int)(2 * vl);
        }

        if (c < cols) {
            unsigned long g = 0;
            unsigned long x0 = row0[c];
            if (x0 != 0) g = x0;
            unsigned long x1 = row1[c];
            if (x1 != 0) {
                if (g == 0) {
                    g = x1;
                } else {
                    unsigned long a = g;
                    unsigned long b = x1;
                    while (b != 0) {
                        unsigned long t = a % b;
                        a = b;
                        b = t;
                    }
                    g = a;
                }
            }
            if (g > 1) {
                row0[c] /= g;
                row1[c] /= g;
            }
        }
    }

    if (rows & 1) {
        unsigned long *row0 =
            matrix + (unsigned long)(rows - 1) * (unsigned long)stride;
        for (int c = 0; c < cols; c += 2) {
            int c_last = (c + 1 < cols) ? (c + 1) : c;
            unsigned long g = 0;
            unsigned long x0 = row0[c];
            if (x0 != 0) g = x0;
            if (c_last != c) {
                unsigned long x1 = row0[c_last];
                if (x1 != 0) {
                    if (g == 0) {
                        g = x1;
                    } else {
                        unsigned long a = g;
                        unsigned long b = x1;
                        while (b != 0) {
                            unsigned long t = a % b;
                            a = b;
                            b = t;
                        }
                        g = a;
                    }
                }
            }
            if (g > 1) {
                row0[c] /= g;
                if (c_last != c) row0[c_last] /= g;
            }
        }
    }
}
