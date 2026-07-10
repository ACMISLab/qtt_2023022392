/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1520
 * Dataset record id: teacher::codenet_36742eb8b3cbdd1d_variant_a::grounded_direct_v1
 * sample_id: codenet_36742eb8b3cbdd1d_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int scan_triplet_table(const int *table, int rows, int stride, int x, int y, int z,
                       int *first_hit, int *hit_count, int *l1_total) {
    int i;
    int found = 0;
    int matches = 0;
    int best_row = -1;
    int best_dist = 0x7fffffff;
    int dist_sum = 0;

    for (i = 0; i < rows; ++i) {
        const int *row = table + i * stride;
        int dx = row[0] - x;
        int dy = row[1] - y;
        int dz = row[2] - z;
        int dist = (dx < 0 ? -dx : dx) + (dy < 0 ? -dy : dy) + (dz < 0 ? -dz : dz);

        dist_sum += dist;
        if (dist < best_dist) {
            best_dist = dist;
            best_row = i;
        }

        if (row[0] == x && row[1] == y && row[2] == z) {
            if (!found) {
                *first_hit = i;
                found = 1;
            }
            ++matches;
        }
    }

    if (!found) {
        *first_hit = best_row;
    }
    *hit_count = matches;
    *l1_total = dist_sum;
    return found;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int scan_triplet_table(const int *table, int rows, int stride, int x, int y, int z, int *first_hit, int *hit_count, int *l1_total)
{
    if (rows <= 0) {
        *first_hit = -1;
        *hit_count = 0;
        *l1_total = 0;
        return 0;
    }

    const int32_t *t32 = (const int32_t *)table;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)rows);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t vmax_i32 = __riscv_vmv_v_x_i32m1(0x7fffffff, vlmax);
    const vuint32m1_t vmax_u32 = __riscv_vmv_v_x_u32m1(0xffffffffu, vlmax);

    vint32m1_t vacc_dist = vzero;
    vint32m1_t vacc_matches = vzero;
    vint32m1_t vbest_dist = vmax_i32;
    vuint32m1_t vbest_idx = __riscv_vmv_v_x_u32m1(0, vlmax);
    vuint32m1_t vfirst_idx = vmax_u32;

    int i = 0;
    while (i < rows) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(rows - i));

        const int32_t *base0 = t32 + (ptrdiff_t)i * (ptrdiff_t)stride + 0;
        const int32_t *base1 = t32 + (ptrdiff_t)i * (ptrdiff_t)stride + 1;
        const int32_t *base2 = t32 + (ptrdiff_t)i * (ptrdiff_t)stride + 2;

        vint32m1_t v0 = __riscv_vlse32_v_i32m1(base0, byte_stride, vl);
        vint32m1_t v1 = __riscv_vlse32_v_i32m1(base1, byte_stride, vl);
        vint32m1_t v2 = __riscv_vlse32_v_i32m1(base2, byte_stride, vl);

        vint32m1_t vdx = __riscv_vsub_vx_i32m1(v0, x, vl);
        vbool32_t mdx_neg = __riscv_vmslt_vx_i32m1_b32(vdx, 0, vl);
        vint32m1_t vdx_neg = __riscv_vneg_v_i32m1(vdx, vl);
        vdx = __riscv_vmerge_vvm_i32m1(vdx, vdx_neg, mdx_neg, vl);

        vint32m1_t vdy = __riscv_vsub_vx_i32m1(v1, y, vl);
        vbool32_t mdy_neg = __riscv_vmslt_vx_i32m1_b32(vdy, 0, vl);
        vint32m1_t vdy_neg = __riscv_vneg_v_i32m1(vdy, vl);
        vdy = __riscv_vmerge_vvm_i32m1(vdy, vdy_neg, mdy_neg, vl);

        vint32m1_t vdz = __riscv_vsub_vx_i32m1(v2, z, vl);
        vbool32_t mdz_neg = __riscv_vmslt_vx_i32m1_b32(vdz, 0, vl);
        vint32m1_t vdz_neg = __riscv_vneg_v_i32m1(vdz, vl);
        vdz = __riscv_vmerge_vvm_i32m1(vdz, vdz_neg, mdz_neg, vl);

        vint32m1_t vdist = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(vdx, vdy, vl), vdz, vl);
        vacc_dist = __riscv_vadd_vv_i32m1(vacc_dist, vdist, vl);

        vuint32m1_t vidx = __riscv_vadd_vx_u32m1(__riscv_vid_v_u32m1(vl), (uint32_t)i, vl);

        vbool32_t mx0 = __riscv_vmseq_vx_i32m1_b32(v0, x, vl);
        vbool32_t my1 = __riscv_vmseq_vx_i32m1_b32(v1, y, vl);
        vbool32_t mz2 = __riscv_vmseq_vx_i32m1_b32(v2, z, vl);
        vbool32_t mmatch = __riscv_vmand_mm_b32(__riscv_vmand_mm_b32(mx0, my1, vl), mz2, vl);

        vint32m1_t vmatch01 = __riscv_vmerge_vxm_i32m1(__riscv_vmv_v_x_i32m1(0, vl), 1, mmatch, vl);
        vacc_matches = __riscv_vadd_vv_i32m1(vacc_matches, vmatch01, vl);

        vbool32_t munset = __riscv_vmseq_vx_u32m1_b32(vfirst_idx, 0xffffffffu, vl);
        vbool32_t mset = __riscv_vmand_mm_b32(mmatch, munset, vl);
        vfirst_idx = __riscv_vmerge_vvm_u32m1(vfirst_idx, vidx, mset, vl);

        vbool32_t mbetter = __riscv_vmslt_vv_i32m1_b32(vdist, vbest_dist, vl);
        vbest_dist = __riscv_vmerge_vvm_i32m1(vbest_dist, vdist, mbetter, vl);
        vbest_idx = __riscv_vmerge_vvm_u32m1(vbest_idx, vidx, mbetter, vl);

        i += (int)vl;
    }

    int dist_sum = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(vacc_dist, vzero, vlmax));
    int matches = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(vacc_matches, vzero, vlmax));

    int best_dist = __riscv_vmv_x_s_i32m1_i32(__riscv_vredmin_vs_i32m1_i32m1(vbest_dist, vmax_i32, vlmax));
    vbool32_t mmin = __riscv_vmseq_vx_i32m1_b32(vbest_dist, best_dist, vlmax);
    vuint32m1_t vidx_sel = __riscv_vmerge_vvm_u32m1(vmax_u32, vbest_idx, mmin, vlmax);
    int best_row = (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredminu_vs_u32m1_u32m1(vidx_sel, vmax_u32, vlmax));

    uint32_t first_u = __riscv_vmv_x_s_u32m1_u32(__riscv_vredminu_vs_u32m1_u32m1(vfirst_idx, vmax_u32, vlmax));
    int found = (matches != 0);
    if (found) {
        *first_hit = (int)first_u;
    } else {
        *first_hit = best_row;
    }
    *hit_count = matches;
    *l1_total = dist_sum;
    return found;
}
