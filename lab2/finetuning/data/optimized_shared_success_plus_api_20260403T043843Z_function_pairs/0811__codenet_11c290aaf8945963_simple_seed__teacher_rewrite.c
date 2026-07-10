/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0811
 * Dataset record id: teacher::codenet_11c290aaf8945963_simple_seed::grounded_direct_v1
 * sample_id: codenet_11c290aaf8945963_simple_seed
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
int select_min_candidate(const int *biaoji, const int *shuaxin, int n)
{
    int can = -1;
    int min = 0x7fffffff;
    for (int j = 0; j < n; ++j) {
        if (biaoji[j] == 0 && shuaxin[j] < min) {
            can = j;
            min = shuaxin[j];
        }
    }
    return can;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int select_min_candidate(const int *biaoji, const int *shuaxin, int n)
{
    if (n <= 0) return -1;

    const int32_t *pb = (const int32_t *)biaoji;
    const int32_t *ps = (const int32_t *)shuaxin;
    const size_t un = (size_t)n;

    size_t i = 0;
    const size_t vlmax = __riscv_vsetvl_e32m1(un);
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    vuint64m2_t vbest = __riscv_vmv_v_x_u64m2(UINT64_MAX, vlmax);

    while (i < un) {
        const size_t vl = __riscv_vsetvl_e32m1(un - i);

        const vint32m1_t vb = __riscv_vle32_v_i32m1(pb + i, vl);
        const vint32m1_t vs = __riscv_vle32_v_i32m1(ps + i, vl);

        const vbool32_t mb0 = __riscv_vmseq_vx_i32m1_b32(vb, 0, vl);
        const vbool32_t mltmax = __riscv_vmsne_vx_i32m1_b32(vs, 0x7fffffff, vl);
        const vbool32_t mok = __riscv_vmand_mm_b32(mb0, mltmax, vl);

        const vuint32m1_t vidx = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);

        vuint32m1_t uval = __riscv_vreinterpret_v_i32m1_u32m1(vs);
        uval = __riscv_vxor_vx_u32m1(uval, 0x80000000u, vl);

        vuint64m2_t key_hi = __riscv_vwaddu_vx_u64m2(uval, 0, vl);
        key_hi = __riscv_vsll_vx_u64m2(key_hi, 32, vl);
        const vuint64m2_t key_lo = __riscv_vwaddu_vx_u64m2(vidx, 0, vl);
        vuint64m2_t key = __riscv_vor_vv_u64m2(key_hi, key_lo, vl);

        const vuint64m2_t vmax = __riscv_vmv_v_x_u64m2(UINT64_MAX, vl);
        key = __riscv_vmerge_vvm_u64m2(vmax, key, mok, vl);

        vbest = __riscv_vminu_vv_u64m2(vbest, key, vl);
        i += vl;
    }

    const vuint64m1_t vred_init = __riscv_vmv_v_x_u64m1(UINT64_MAX, 1);
    const vuint64m1_t vred = __riscv_vredminu_vs_u64m2_u64m1(vbest, vred_init, vlmax);
    const uint64_t best = __riscv_vmv_x_s_u64m1_u64(vred);
    if (best == UINT64_MAX) return -1;
    return (int)(uint32_t)best;
}
