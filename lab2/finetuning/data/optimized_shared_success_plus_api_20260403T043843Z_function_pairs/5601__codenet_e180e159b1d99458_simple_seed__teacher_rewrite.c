/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5601
 * Dataset record id: teacher::codenet_e180e159b1d99458_simple_seed::grounded_direct_v1
 * sample_id: codenet_e180e159b1d99458_simple_seed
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
long long relax_one_node(int basyo, int nowcos, const int *edge_start, const int *to, const int *cost, int *min_dist) {
    long long cnt = 0;
    for (int i = edge_start[basyo]; i < edge_start[basyo + 1]; i++) {
        int nbasyo = to[i];
        int cand = nowcos + cost[i];
        if (min_dist[nbasyo] > cand) {
            min_dist[nbasyo] = cand;
            cnt++;
        }
    }
    return cnt;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long relax_one_node(int basyo, int nowcos, const int *edge_start, const int *to, const int *cost, int *min_dist)
{
    int start = edge_start[basyo];
    int end = edge_start[basyo + 1];
    if (start >= end)
        return 0;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vuint32m1_t vcnt = __riscv_vmv_v_x_u32m1(0, vlmax);

    for (int i = start; i < end; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(end - i));

        vint32m1_t vto = __riscv_vle32_v_i32m1((const int32_t *)(to + i), vl);
        vint32m1_t vcost = __riscv_vle32_v_i32m1((const int32_t *)(cost + i), vl);
        vint32m1_t vcand = __riscv_vadd_vx_i32m1(vcost, (int32_t)nowcos, vl);

        vuint32m1_t vidx = __riscv_vreinterpret_v_i32m1_u32m1(vto);
        vuint32m1_t voff = __riscv_vsll_vx_u32m1(vidx, 2, vl);

        vint32m1_t vdist = __riscv_vluxei32_v_i32m1((const int32_t *)min_dist, voff, vl);
        vbool32_t m = __riscv_vmsgt_vv_i32m1_b32(vdist, vcand, vl);
        __riscv_vsuxei32_v_i32m1_m(m, (int32_t *)min_dist, voff, vcand, vl);

        vuint32m1_t vone = __riscv_vmv_v_x_u32m1(1, vl);
        vuint32m1_t vinc = __riscv_vmerge_vxm_u32m1(vone, 0, m, vl);
        vcnt = __riscv_vadd_vv_u32m1(vcnt, vinc, vl);

        i += (int)vl;
    }

    vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0, vlmax);
    vuint32m1_t vred = __riscv_vredsum_vs_u32m1_u32m1(vcnt, vzero, vlmax);
    uint32_t cnt32 = 0;
    __riscv_vse32_v_u32m1(&cnt32, vred, (size_t)1);
    return (long long)cnt32;
}
