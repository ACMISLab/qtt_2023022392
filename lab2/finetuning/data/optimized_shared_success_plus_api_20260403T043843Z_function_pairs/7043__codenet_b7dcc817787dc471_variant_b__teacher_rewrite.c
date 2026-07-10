/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7043
 * Dataset record id: teacher::codenet_b7dcc817787dc471_variant_b::grounded_direct_v1
 * sample_id: codenet_b7dcc817787dc471_variant_b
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
int find_monotone_partition_neighborhood(const int *mat, int rows, int cols)
{
    if (mat == 0 || rows < 5 || cols < 5) {
        return 0;
    }

    for (int r = 2; r < rows - 2; ++r) {
        for (int c = 2; c < cols - 2; ++c) {
            int seq_even[9];
            int seq_odd[9];
            int ne = 0;
            int no = 0;
            int ok = 1;
            int idx = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                for (int dc = -1; dc <= 1; ++dc) {
                    int rr = r + dr;
                    int cc = c + dc;
                    int neigh_sum =
                        mat[rr * cols + cc] +
                        mat[(rr - 1) * cols + cc] +
                        mat[(rr + 1) * cols + cc] +
                        mat[rr * cols + (cc - 1)] +
                        mat[rr * cols + (cc + 1)];

                    if (((idx + r + c) & 1) == 0) {
                        seq_even[ne++] = neigh_sum;
                    } else {
                        seq_odd[no++] = neigh_sum;
                    }
                    ++idx;
                }
            }

            for (int i = 1; i < ne; ++i) {
                if (seq_even[i - 1] > seq_even[i]) {
                    ok = 0;
                    break;
                }
            }

            if (ok) {
                for (int i = 1; i < no; ++i) {
                    if (seq_odd[i - 1] > seq_odd[i]) {
                        ok = 0;
                        break;
                    }
                }
            }

            if (ok) {
                return 1;
            }
        }
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_monotone_partition_neighborhood(const int *mat, int rows, int cols)
{
    if (mat == 0 || rows < 5 || cols < 5) {
        return 0;
    }

    for (int r = 2; r < rows - 2; ++r) {
        for (int c = 2; c < cols - 2; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 2 - c));

            vint32m1_t vzero_i32 = __riscv_vmv_v_x_i32m1(0, vl);
            vbool32_t mtrue = __riscv_vmseq_vx_i32m1_b32(vzero_i32, 0, vl);
            vbool32_t mfalse = __riscv_vmsne_vx_i32m1_b32(vzero_i32, 0, vl);

            vbool32_t ok = mtrue;
            vbool32_t has_even = mfalse;
            vbool32_t has_odd = mfalse;
            vint32m1_t prev_even = vzero_i32;
            vint32m1_t prev_odd = vzero_i32;

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vcol_base = __riscv_vadd_vx_u32m1(vid, (unsigned)c, vl);

            int idx = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                for (int dc = -1; dc <= 1; ++dc) {
                    int rr = r + dr;
                    int cc = c + dc;

                    const int32_t *p0 = (const int32_t *)(mat + rr * cols + cc);
                    const int32_t *p1 = (const int32_t *)(mat + (rr - 1) * cols + cc);
                    const int32_t *p2 = (const int32_t *)(mat + (rr + 1) * cols + cc);
                    const int32_t *p3 = (const int32_t *)(mat + rr * cols + (cc - 1));
                    const int32_t *p4 = (const int32_t *)(mat + rr * cols + (cc + 1));

                    vint32m1_t v0 = __riscv_vle32_v_i32m1(p0, vl);
                    vint32m1_t v1 = __riscv_vle32_v_i32m1(p1, vl);
                    vint32m1_t v2 = __riscv_vle32_v_i32m1(p2, vl);
                    vint32m1_t v3 = __riscv_vle32_v_i32m1(p3, vl);
                    vint32m1_t v4 = __riscv_vle32_v_i32m1(p4, vl);

                    vint32m1_t sum = __riscv_vadd_vv_i32m1(v0, v1, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, v2, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, v3, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, v4, vl);

                    vuint32m1_t vpar = __riscv_vadd_vx_u32m1(vcol_base, (unsigned)(r + idx), vl);
                    vuint32m1_t vpar1 = __riscv_vand_vx_u32m1(vpar, 1u, vl);
                    vbool32_t even_lane = __riscv_vmseq_vx_u32m1_b32(vpar1, 0u, vl);

                    vbool32_t do_even = __riscv_vmand_mm_b32(ok, even_lane, vl);
                    vbool32_t do_odd = __riscv_vmand_mm_b32(ok, __riscv_vmnot_m_b32(even_lane, vl), vl);

                    vbool32_t set_even = __riscv_vmand_mm_b32(do_even, __riscv_vmnot_m_b32(has_even, vl), vl);
                    prev_even = __riscv_vmerge_vvm_i32m1(prev_even, sum, set_even, vl);
                    has_even = __riscv_vmor_mm_b32(has_even, set_even, vl);

                    vbool32_t cont_even = __riscv_vmand_mm_b32(do_even, has_even, vl);
                    vbool32_t gt_even = __riscv_vmsgt_vv_i32m1_b32(prev_even, sum, vl);
                    vbool32_t bad_even = __riscv_vmand_mm_b32(cont_even, gt_even, vl);
                    ok = __riscv_vmand_mm_b32(ok, __riscv_vmnot_m_b32(bad_even, vl), vl);
                    vbool32_t upd_even = __riscv_vmand_mm_b32(cont_even, __riscv_vmnot_m_b32(gt_even, vl), vl);
                    prev_even = __riscv_vmerge_vvm_i32m1(prev_even, sum, upd_even, vl);

                    vbool32_t set_odd = __riscv_vmand_mm_b32(do_odd, __riscv_vmnot_m_b32(has_odd, vl), vl);
                    prev_odd = __riscv_vmerge_vvm_i32m1(prev_odd, sum, set_odd, vl);
                    has_odd = __riscv_vmor_mm_b32(has_odd, set_odd, vl);

                    vbool32_t cont_odd = __riscv_vmand_mm_b32(do_odd, has_odd, vl);
                    vbool32_t gt_odd = __riscv_vmsgt_vv_i32m1_b32(prev_odd, sum, vl);
                    vbool32_t bad_odd = __riscv_vmand_mm_b32(cont_odd, gt_odd, vl);
                    ok = __riscv_vmand_mm_b32(ok, __riscv_vmnot_m_b32(bad_odd, vl), vl);
                    vbool32_t upd_odd = __riscv_vmand_mm_b32(cont_odd, __riscv_vmnot_m_b32(gt_odd, vl), vl);
                    prev_odd = __riscv_vmerge_vvm_i32m1(prev_odd, sum, upd_odd, vl);

                    ++idx;
                }
            }

            if (__riscv_vcpop_m_b32(ok, vl) != 0) {
                return 1;
            }

            c += (int)vl;
        }
    }

    return 0;
}
