/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3343
 * Dataset record id: teacher::codenet_7f231eb99144285f_simple_seed::grounded_direct_v1
 * sample_id: codenet_7f231eb99144285f_simple_seed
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
int search(int p, const int *t) {
    int maxid = -1;
    int maxn = 0;
    for (int k = 0; k < p; k++) {
        int v = *(t + k);
        if (maxid < 0 || v < maxn) {
            maxn = v;
            maxid = k;
        }
    }
    return maxid;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int search(int p, const int *t)
{
    if (p <= 0) {
        return -1;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)p);
    vuint64m2_t vbest = __riscv_vmv_v_x_u64m2(~(uint64_t)0, vlmax);

    int k = 0;
    while (k < p) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(p - k));

        vint32m1_t vt = __riscv_vle32_v_i32m1((const int32_t *)(t + k), vl);
        vuint32m1_t vbits = __riscv_vreinterpret_v_i32m1_u32m1(vt);
        vbits = __riscv_vxor_vx_u32m1(vbits, 0x80000000u, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vidx = __riscv_vadd_vx_u32m1(vid, (uint32_t)k, vl);

        vuint64m2_t vval64 = __riscv_vzext_vf2_u64m2(vbits, vl);
        vuint64m2_t vidx64 = __riscv_vzext_vf2_u64m2(vidx, vl);
        vuint64m2_t key_hi = __riscv_vsll_vx_u64m2(vval64, 32, vl);
        vuint64m2_t key = __riscv_vor_vv_u64m2(key_hi, vidx64, vl);

        vbest = __riscv_vminu_vv_u64m2_tu(vbest, vbest, key, vl);
        k += (int)vl;
    }

    vuint64m1_t red = __riscv_vredminu_vs_u64m2_u64m1(
        vbest, __riscv_vmv_v_x_u64m1(~(uint64_t)0, 1), vlmax);
    uint64_t best_key = __riscv_vmv_x_s_u64m1_u64(red);
    return (int)(uint32_t)best_key;
}
