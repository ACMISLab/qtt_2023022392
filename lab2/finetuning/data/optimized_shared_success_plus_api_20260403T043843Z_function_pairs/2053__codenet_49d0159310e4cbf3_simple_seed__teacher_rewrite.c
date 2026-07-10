/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2053
 * Dataset record id: teacher::codenet_49d0159310e4cbf3_simple_seed::grounded_direct_v1
 * sample_id: codenet_49d0159310e4cbf3_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
int find_maxdist_from_sorted_desc(const int *restrict p, int nmin, int nmax) {
    int maxdist = nmax;
    for (int n = nmax; n >= nmin; --n) {
        int best_gap = p[maxdist - 1] - p[maxdist];
        int cur_gap = p[n - 1] - p[n];
        maxdist = (best_gap < cur_gap) ? n : maxdist;
    }
    return maxdist;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_maxdist_from_sorted_desc(const int *restrict p, int nmin, int nmax)
{
    if (nmax < nmin) {
        return nmax;
    }

    const size_t count = (size_t)(nmax - nmin + 1);
    size_t vlmax = __riscv_vsetvl_e32m1(count);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);

    vuint64m2_t vbest = __riscv_vmv_v_x_u64m2(0, vlmax);
    vuint64m2_t vzero = __riscv_vmv_v_x_u64m2(0, vlmax);

    for (size_t off = 0; off < count; off += vlmax) {
        size_t remaining = count - off;
        vbool32_t m_active = __riscv_vmsltu_vx_u32m1_b32(vid, remaining, vlmax);

        const int32_t *base_cur = (const int32_t *)(p + (ptrdiff_t)nmin + (ptrdiff_t)off);
        const int32_t *base_prev = base_cur - 1;

        vint32m1_t vprev = __riscv_vle32_v_i32m1_m(m_active, base_prev, vlmax);
        vint32m1_t vcur = __riscv_vle32_v_i32m1_m(m_active, base_cur, vlmax);
        vint32m1_t vgap = __riscv_vsub_vv_i32m1(vprev, vcur, vlmax);

        vuint32m1_t ord = __riscv_vreinterpret_v_i32m1_u32m1(vgap);
        ord = __riscv_vxor_vx_u32m1(ord, 0x80000000u, vlmax);

        vuint32m1_t idx = __riscv_vadd_vx_u32m1(vid, (uint32_t)(nmin + (int)off), vlmax);

        vuint64m2_t ord64 = __riscv_vzext_vf2_u64m2(ord, vlmax);
        vuint64m2_t idx64 = __riscv_vzext_vf2_u64m2(idx, vlmax);
        vuint64m2_t key = __riscv_vor_vv_u64m2(__riscv_vsll_vx_u64m2(ord64, 32, vlmax), idx64, vlmax);

        vbool32_t m_inactive = __riscv_vmnot_m_b32(m_active, vlmax);
        key = __riscv_vmerge_vvm_u64m2(key, vzero, m_inactive, vlmax);
        vbest = __riscv_vmaxu_vv_u64m2(vbest, key, vlmax);
    }

    vuint64m1_t vinit = __riscv_vmv_v_x_u64m1(0, (size_t)1);
    vuint64m1_t vred = __riscv_vredmaxu_vs_u64m2_u64m1(vbest, vinit, vlmax);
    uint64_t best_key = 0;
    __riscv_vse64_v_u64m1(&best_key, vred, (size_t)1);

    return (int)(uint32_t)best_key;
}
