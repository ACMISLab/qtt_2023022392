/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7310
 * Dataset record id: teacher::codenet_cb75a21591c48723_variant_b::grounded_direct_v1
 * sample_id: codenet_cb75a21591c48723_variant_b
 * split: test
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
void compare_matrix_hits(const int *a, const int *b, int rows, int cols, int *hit, int *blow) {
    *hit = 0;
    *blow = 0;
    if (rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int idx = r * cols + c;
            int val = a[idx];

            if (val == b[idx]) {
                (*hit)++;
                continue;
            }

            int r0 = (r > 0) ? (r - 1) : r;
            int r1 = (r + 1 < rows) ? (r + 1) : r;
            int c0 = (c > 0) ? (c - 1) : c;
            int c1 = (c + 1 < cols) ? (c + 1) : c;
            int found = 0;

            for (int rr = r0; rr <= r1 && !found; ++rr) {
                int base = rr * cols;
                for (int cc = c0; cc <= c1; ++cc) {
                    if (rr == r && cc == c) {
                        continue;
                    }
                    if (val == b[base + cc]) {
                        found = 1;
                        break;
                    }
                }
            }

            if (found) {
                (*blow)++;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void compare_matrix_hits(const int *a, const int *b, int rows, int cols, int *hit, int *blow)
{
    *hit = 0;
    *blow = 0;
    if (rows <= 0 || cols <= 0) {
        return;
    }

    int hit_count = 0;
    int blow_count = 0;

    for (int r = 0; r < rows; ++r) {
        const int *arow = a + (ptrdiff_t)r * (ptrdiff_t)cols;
        const int *brow = b + (ptrdiff_t)r * (ptrdiff_t)cols;

        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t va = __riscv_vle32_v_i32m1(arow + c, vl);
            vint32m1_t vb0 = __riscv_vle32_v_i32m1(brow + c, vl);
            vbool32_t m_eq = __riscv_vmseq_vv_i32m1_b32(va, vb0, vl);
            hit_count += (int)__riscv_vcpop_m_b32(m_eq, vl);
            c += (int)vl;
        }

        if (cols >= 1) {
            for (int edge = 0; edge < 2; ++edge) {
                int cc_idx = (edge == 0) ? 0 : (cols - 1);
                if (cc_idx < 0 || cc_idx >= cols) {
                    continue;
                }
                int idx = r * cols + cc_idx;
                int val = a[idx];
                if (val == b[idx]) {
                    continue;
                }

                int r0 = (r > 0) ? (r - 1) : r;
                int r1 = (r + 1 < rows) ? (r + 1) : r;
                int c0 = (cc_idx > 0) ? (cc_idx - 1) : cc_idx;
                int c1 = (cc_idx + 1 < cols) ? (cc_idx + 1) : cc_idx;
                int found = 0;

                for (int rr = r0; rr <= r1 && !found; ++rr) {
                    int base = rr * cols;
                    for (int cc = c0; cc <= c1; ++cc) {
                        if (rr == r && cc == cc_idx) {
                            continue;
                        }
                        if (val == b[base + cc]) {
                            found = 1;
                            break;
                        }
                    }
                }
                if (found) {
                    blow_count++;
                }

                if (cols == 1) {
                    break;
                }
            }
        }

        if (cols >= 3) {
            const int *b_up = (r > 0) ? (b + (ptrdiff_t)(r - 1) * (ptrdiff_t)cols) : 0;
            const int *b_dn = (r + 1 < rows) ? (b + (ptrdiff_t)(r + 1) * (ptrdiff_t)cols) : 0;

            int cc = 1;
            while (cc < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - cc));

                vint32m1_t va = __riscv_vle32_v_i32m1(arow + cc, vl);
                vint32m1_t vb0 = __riscv_vle32_v_i32m1(brow + cc, vl);
                vbool32_t m_mis = __riscv_vmsne_vv_i32m1_b32(va, vb0, vl);

                vbool32_t m_any = __riscv_vmseq_vv_i32m1_b32(va, __riscv_vle32_v_i32m1(brow + (cc - 1), vl), vl);
                m_any = __riscv_vmor_mm_b32(m_any, __riscv_vmseq_vv_i32m1_b32(va, __riscv_vle32_v_i32m1(brow + (cc + 1), vl), vl), vl);

                if (b_up != 0) {
                    vint32m1_t vbu_m1 = __riscv_vle32_v_i32m1(b_up + (cc - 1), vl);
                    vint32m1_t vbu_0 = __riscv_vle32_v_i32m1(b_up + cc, vl);
                    vint32m1_t vbu_p1 = __riscv_vle32_v_i32m1(b_up + (cc + 1), vl);
                    vbool32_t mu = __riscv_vmseq_vv_i32m1_b32(va, vbu_m1, vl);
                    mu = __riscv_vmor_mm_b32(mu, __riscv_vmseq_vv_i32m1_b32(va, vbu_0, vl), vl);
                    mu = __riscv_vmor_mm_b32(mu, __riscv_vmseq_vv_i32m1_b32(va, vbu_p1, vl), vl);
                    m_any = __riscv_vmor_mm_b32(m_any, mu, vl);
                }

                if (b_dn != 0) {
                    vint32m1_t vbd_m1 = __riscv_vle32_v_i32m1(b_dn + (cc - 1), vl);
                    vint32m1_t vbd_0 = __riscv_vle32_v_i32m1(b_dn + cc, vl);
                    vint32m1_t vbd_p1 = __riscv_vle32_v_i32m1(b_dn + (cc + 1), vl);
                    vbool32_t md = __riscv_vmseq_vv_i32m1_b32(va, vbd_m1, vl);
                    md = __riscv_vmor_mm_b32(md, __riscv_vmseq_vv_i32m1_b32(va, vbd_0, vl), vl);
                    md = __riscv_vmor_mm_b32(md, __riscv_vmseq_vv_i32m1_b32(va, vbd_p1, vl), vl);
                    m_any = __riscv_vmor_mm_b32(m_any, md, vl);
                }

                vbool32_t m_blow = __riscv_vmand_mm_b32(m_mis, m_any, vl);
                blow_count += (int)__riscv_vcpop_m_b32(m_blow, vl);
                cc += (int)vl;
            }
        }
    }

    *hit = hit_count;
    *blow = blow_count;
}
