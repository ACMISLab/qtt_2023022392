/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6748
 * Dataset record id: teacher::codenet_3b2312c0f275f65a_variant_a::grounded_direct_v1
 * sample_id: codenet_3b2312c0f275f65a_variant_a
 * split: val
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
int score_digit_stream(const int *target, const int *probe, int count, int stride, int *hits, int *misplaced) {
    if (target == 0 || probe == 0 || hits == 0 || misplaced == 0 || count <= 0 || stride <= 0) {
        return -1;
    }

    int target_freq[10];
    int probe_freq[10];
    for (int d = 0; d < 10; ++d) {
        target_freq[d] = 0;
        probe_freq[d] = 0;
    }

    int h = 0;
    for (int i = 0; i < count; ++i) {
        int pos = i * stride;
        int tv = *(target + pos);
        int pv = *(probe + pos);

        if ((unsigned)tv >= 10u || (unsigned)pv >= 10u) {
            continue;
        }

        if (tv == pv) {
            h += 1;
        } else {
            target_freq[tv] += 1;
            probe_freq[pv] += 1;
        }
    }

    int m = 0;
    for (int d = 0; d < 10; ++d) {
        m += (target_freq[d] < probe_freq[d]) ? target_freq[d] : probe_freq[d];
    }

    *hits = h;
    *misplaced = m;
    return h + m;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int score_digit_stream(const int *target, const int *probe, int count, int stride, int *hits, int *misplaced)
{
    if (target == 0 || probe == 0 || hits == 0 || misplaced == 0 || count <= 0 || stride <= 0) {
        return -1;
    }

    int h = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vl = __riscv_vsetvl_e32m1((size_t)count);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);

    vint32m1_t vhit = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vmismatch = __riscv_vmv_v_x_i32m1(0, vl);

    vint32m1_t vdiff0 = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vdiff1 = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vdiff2 = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vdiff3 = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vdiff4 = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vdiff5 = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vdiff6 = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vdiff7 = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vdiff8 = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vdiff9 = __riscv_vmv_v_x_i32m1(0, vl);

    int i = 0;
    for (; i + (int)vl <= count; i += (int)vl) {
        const int32_t *tbase = (const int32_t *)(target + (ptrdiff_t)i * (ptrdiff_t)stride);
        const int32_t *pbase = (const int32_t *)(probe + (ptrdiff_t)i * (ptrdiff_t)stride);

        vint32m1_t vt = __riscv_vlse32_v_i32m1(tbase, byte_stride, vl);
        vint32m1_t vp = __riscv_vlse32_v_i32m1(pbase, byte_stride, vl);

        vuint32m1_t vtu = __riscv_vreinterpret_v_i32m1_u32m1(vt);
        vuint32m1_t vpu = __riscv_vreinterpret_v_i32m1_u32m1(vp);
        vbool32_t mtv = __riscv_vmsltu_vx_u32m1_b32(vtu, 10, vl);
        vbool32_t mpv = __riscv_vmsltu_vx_u32m1_b32(vpu, 10, vl);
        vbool32_t mvalid = __riscv_vmand_mm_b32(mtv, mpv, vl);

        vbool32_t meq = __riscv_vmseq_vv_i32m1_b32(vt, vp, vl);
        vbool32_t mhit = __riscv_vmand_mm_b32(mvalid, meq, vl);
        vbool32_t mmis = __riscv_vmand_mm_b32(mvalid, __riscv_vmnot_m_b32(meq, vl), vl);

        vhit = __riscv_vadd_vv_i32m1(vhit, __riscv_vmerge_vvm_i32m1(vzero, vone, mhit, vl), vl);
        vmismatch = __riscv_vadd_vv_i32m1(vmismatch, __riscv_vmerge_vvm_i32m1(vzero, vone, mmis, vl), vl);

        vbool32_t m;

        m = __riscv_vmand_mm_b32(__riscv_vmseq_vx_i32m1_b32(vt, 0, vl), mmis, vl);
        vdiff0 = __riscv_vadd_vv_i32m1(vdiff0, __riscv_vmerge_vvm_i32m1(vzero, vone, m, vl), vl);
        m = __riscv_vmand_mm_b32(__riscv_vmseq_vx_i32m1_b32(vp, 0, vl), mmis, vl);
        vdiff0 = __riscv_vsub_vv_i32m1(vdiff0, __riscv_vmerge_vvm_i32m1(vzero, vone, m, vl), vl);

        m = __riscv_vmand_mm_b32(__riscv_vmseq_vx_i32m1_b32(vt, 1, vl), mmis, vl);
        vdiff1 = __riscv_vadd_vv_i32m1(vdiff1, __riscv_vmerge_vvm_i32m1(vzero, vone, m, vl), vl);
        m = __riscv_vmand_mm_b32(__riscv_vmseq_vx_i32m1_b32(vp, 1, vl), mmis, vl);
        vdiff1 = __riscv_vsub_vv_i32m1(vdiff1, __riscv_vmerge_vvm_i32m1(vzero, vone, m, vl), vl);

        m = __riscv_vmand_mm_b32(__riscv_vmseq_vx_i32m1_b32(vt, 2, vl), mmis, vl);
        vdiff2 = __riscv_vadd_vv_i32m1(vdiff2, __riscv_vmerge_vvm_i32m1(vzero, vone, m, vl), vl);
        m = __riscv_vmand_mm_b32(__riscv_vmseq_vx_i32m1_b32(vp, 2, vl), mmis, vl);
        vdiff2 = __riscv_vsub_vv_i32m1(vdiff2, __riscv_vmerge_vvm_i32m1(vzero, vone, m, vl), vl);

        m = __riscv_vmand_mm_b32(__riscv_vmseq_vx_i32m1_b32(vt, 3, vl), mmis, vl);
        vdiff3 = __riscv_vadd_vv_i32m1(vdiff3, __riscv_vmerge_vvm_i32m1(vzero, vone, m, vl), vl);
        m = __riscv_vmand_mm_b32(__riscv_vmseq_vx_i32m1_b32(vp, 3, vl), mmis, vl);
        vdiff3 = __riscv_vsub_vv_i32m1(vdiff3, __riscv_vmerge_vvm_i32m1(vzero, vone, m, vl), vl);

        m = __riscv_vmand_mm_b32(__riscv_vmseq_vx_i32m1_b32(vt, 4, vl), mmis, vl);
        vdiff4 = __riscv_vadd_vv_i32m1(vdiff4, __riscv_vmerge_vvm_i32m1(vzero, vone, m, vl), vl);
        m = __riscv_vmand_mm_b32(__riscv_vmseq_vx_i32m1_b32(vp, 4, vl), mmis, vl);
        vdiff4 = __riscv_vsub_vv_i32m1(vdiff4, __riscv_vmerge_vvm_i32m1(vzero, vone, m, vl), vl);

        m = __riscv_vmand_mm_b32(__riscv_vmseq_vx_i32m1_b32(vt, 5, vl), mmis, vl);
        vdiff5 = __riscv_vadd_vv_i32m1(vdiff5, __riscv_vmerge_vvm_i32m1(vzero, vone, m, vl), vl);
        m = __riscv_vmand_mm_b32(__riscv_vmseq_vx_i32m1_b32(vp, 5, vl), mmis, vl);
        vdiff5 = __riscv_vsub_vv_i32m1(vdiff5, __riscv_vmerge_vvm_i32m1(vzero, vone, m, vl), vl);

        m = __riscv_vmand_mm_b32(__riscv_vmseq_vx_i32m1_b32(vt, 6, vl), mmis, vl);
        vdiff6 = __riscv_vadd_vv_i32m1(vdiff6, __riscv_vmerge_vvm_i32m1(vzero, vone, m, vl), vl);
        m = __riscv_vmand_mm_b32(__riscv_vmseq_vx_i32m1_b32(vp, 6, vl), mmis, vl);
        vdiff6 = __riscv_vsub_vv_i32m1(vdiff6, __riscv_vmerge_vvm_i32m1(vzero, vone, m, vl), vl);

        m = __riscv_vmand_mm_b32(__riscv_vmseq_vx_i32m1_b32(vt, 7, vl), mmis, vl);
        vdiff7 = __riscv_vadd_vv_i32m1(vdiff7, __riscv_vmerge_vvm_i32m1(vzero, vone, m, vl), vl);
        m = __riscv_vmand_mm_b32(__riscv_vmseq_vx_i32m1_b32(vp, 7, vl), mmis, vl);
        vdiff7 = __riscv_vsub_vv_i32m1(vdiff7, __riscv_vmerge_vvm_i32m1(vzero, vone, m, vl), vl);

        m = __riscv_vmand_mm_b32(__riscv_vmseq_vx_i32m1_b32(vt, 8, vl), mmis, vl);
        vdiff8 = __riscv_vadd_vv_i32m1(vdiff8, __riscv_vmerge_vvm_i32m1(vzero, vone, m, vl), vl);
        m = __riscv_vmand_mm_b32(__riscv_vmseq_vx_i32m1_b32(vp, 8, vl), mmis, vl);
        vdiff8 = __riscv_vsub_vv_i32m1(vdiff8, __riscv_vmerge_vvm_i32m1(vzero, vone, m, vl), vl);

        m = __riscv_vmand_mm_b32(__riscv_vmseq_vx_i32m1_b32(vt, 9, vl), mmis, vl);
        vdiff9 = __riscv_vadd_vv_i32m1(vdiff9, __riscv_vmerge_vvm_i32m1(vzero, vone, m, vl), vl);
        m = __riscv_vmand_mm_b32(__riscv_vmseq_vx_i32m1_b32(vp, 9, vl), mmis, vl);
        vdiff9 = __riscv_vsub_vv_i32m1(vdiff9, __riscv_vmerge_vvm_i32m1(vzero, vone, m, vl), vl);
    }

    int32_t tmp = 0;
    __riscv_vse32_v_i32m1(&tmp, __riscv_vredsum_vs_i32m1_i32m1(vhit, vzero, vl), 1);
    h += (int)tmp;

    __riscv_vse32_v_i32m1(&tmp, __riscv_vredsum_vs_i32m1_i32m1(vmismatch, vzero, vl), 1);
    int mismatch_total = (int)tmp;

    int diff[10];
    __riscv_vse32_v_i32m1(&tmp, __riscv_vredsum_vs_i32m1_i32m1(vdiff0, vzero, vl), 1);
    diff[0] = (int)tmp;
    __riscv_vse32_v_i32m1(&tmp, __riscv_vredsum_vs_i32m1_i32m1(vdiff1, vzero, vl), 1);
    diff[1] = (int)tmp;
    __riscv_vse32_v_i32m1(&tmp, __riscv_vredsum_vs_i32m1_i32m1(vdiff2, vzero, vl), 1);
    diff[2] = (int)tmp;
    __riscv_vse32_v_i32m1(&tmp, __riscv_vredsum_vs_i32m1_i32m1(vdiff3, vzero, vl), 1);
    diff[3] = (int)tmp;
    __riscv_vse32_v_i32m1(&tmp, __riscv_vredsum_vs_i32m1_i32m1(vdiff4, vzero, vl), 1);
    diff[4] = (int)tmp;
    __riscv_vse32_v_i32m1(&tmp, __riscv_vredsum_vs_i32m1_i32m1(vdiff5, vzero, vl), 1);
    diff[5] = (int)tmp;
    __riscv_vse32_v_i32m1(&tmp, __riscv_vredsum_vs_i32m1_i32m1(vdiff6, vzero, vl), 1);
    diff[6] = (int)tmp;
    __riscv_vse32_v_i32m1(&tmp, __riscv_vredsum_vs_i32m1_i32m1(vdiff7, vzero, vl), 1);
    diff[7] = (int)tmp;
    __riscv_vse32_v_i32m1(&tmp, __riscv_vredsum_vs_i32m1_i32m1(vdiff8, vzero, vl), 1);
    diff[8] = (int)tmp;
    __riscv_vse32_v_i32m1(&tmp, __riscv_vredsum_vs_i32m1_i32m1(vdiff9, vzero, vl), 1);
    diff[9] = (int)tmp;

    for (; i < count; ++i) {
        int tv = target[(ptrdiff_t)i * (ptrdiff_t)stride];
        int pv = probe[(ptrdiff_t)i * (ptrdiff_t)stride];
        if ((unsigned)tv >= 10u || (unsigned)pv >= 10u) {
            continue;
        }
        if (tv == pv) {
            h += 1;
        } else {
            mismatch_total += 1;
            diff[tv] += 1;
            diff[pv] -= 1;
        }
    }

    int sum_abs = 0;
    for (int d = 0; d < 10; ++d) {
        int v = diff[d];
        sum_abs += (v < 0) ? -v : v;
    }
    int m = mismatch_total - (sum_abs >> 1);

    *hits = h;
    *misplaced = m;
    return h + m;
}
