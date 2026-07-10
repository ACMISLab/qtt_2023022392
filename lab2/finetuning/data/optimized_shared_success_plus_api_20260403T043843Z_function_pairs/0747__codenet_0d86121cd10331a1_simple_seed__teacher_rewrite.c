/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0747
 * Dataset record id: teacher::codenet_0d86121cd10331a1_simple_seed::grounded_direct_v1
 * sample_id: codenet_0d86121cd10331a1_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int pick_and_mark_min_dist(const int *dist, int *checked, int town_num, int inf)
{
    int min_i = -1;
    int min_v = 0;
    for (int i = 0; i < town_num; i++) {
        int d = dist[i];
        if (checked[i] || d == inf) continue;
        if (min_i < 0 || d < min_v) {
            min_i = i;
            min_v = d;
        }
    }
    if (min_i >= 0) checked[min_i] = 1;
    return min_i;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int pick_and_mark_min_dist(const int *dist, int *checked, int town_num, int inf)
{
    const uint64_t max_key = ~(uint64_t)0;
    const size_t vlmax = __riscv_vsetvlmax_e64m2();
    vuint64m2_t vbest = __riscv_vmv_v_x_u64m2(max_key, vlmax);

    int i = 0;
    while (i < town_num) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(town_num - i));

        vint32m1_t vdist = __riscv_vle32_v_i32m1((const int32_t *)(dist + i), vl);
        vint32m1_t vchk = __riscv_vle32_v_i32m1((const int32_t *)(checked + i), vl);

        vbool32_t mchecked = __riscv_vmsne_vx_i32m1_b32(vchk, 0, vl);
        vbool32_t minf = __riscv_vmseq_vx_i32m1_b32(vdist, inf, vl);
        vbool32_t minvalid = __riscv_vmor_mm_b32(mchecked, minf, vl);

        vuint32m1_t uval = __riscv_vreinterpret_v_i32m1_u32m1(vdist);
        uval = __riscv_vxor_vx_u32m1(uval, 0x80000000u, vl);
        uval = __riscv_vmerge_vxm_u32m1(uval, 0xFFFFFFFFu, minvalid, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vid = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
        vid = __riscv_vmerge_vxm_u32m1(vid, 0xFFFFFFFFu, minvalid, vl);

        vuint64m2_t uval64 = __riscv_vzext_vf2_u64m2(uval, vl);
        uval64 = __riscv_vsll_vx_u64m2(uval64, 32, vl);
        vuint64m2_t vid64 = __riscv_vzext_vf2_u64m2(vid, vl);
        vuint64m2_t vkey = __riscv_vor_vv_u64m2(uval64, vid64, vl);

        vbest = __riscv_vminu_vv_u64m2(vbest, vkey, vl);
        i += (int)vl;
    }

    vuint64m1_t vinit = __riscv_vmv_v_x_u64m1(max_key, 1);
    vuint64m1_t vred = __riscv_vredminu_vs_u64m2_u64m1(vbest, vinit, vlmax);
    uint64_t best_key = __riscv_vmv_x_s_u64m1_u64(vred);
    if (best_key == max_key) return -1;

    int min_i = (int)(uint32_t)best_key;
    checked[min_i] = 1;
    return min_i;
}
