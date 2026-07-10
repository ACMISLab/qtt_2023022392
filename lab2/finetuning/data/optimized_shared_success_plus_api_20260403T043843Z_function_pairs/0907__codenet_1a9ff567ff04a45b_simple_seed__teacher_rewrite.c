/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0907
 * Dataset record id: teacher::codenet_1a9ff567ff04a45b_simple_seed::grounded_direct_v1
 * sample_id: codenet_1a9ff567ff04a45b_simple_seed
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
int max_adjacent_diff_index(const int *restrict p, int nin, int nax) {
    int res = 0;
    int resi = nin;
    nin--;
    nax--;
    for (int i = nin; i <= nax; ++i) {
        int d = p[i] - p[i + 1];
        if (res <= d) {
            res = d;
            resi = i + 1;
        }
    }
    return resi;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int max_adjacent_diff_index(const int *restrict p, int nin, int nax)
{
    int resi = nin;

    int start = nin - 1;
    int end = nax - 1;
    if (start > end) {
        return resi;
    }

    const int32_t *base = (const int32_t *)(const void *)p;
    int len = end - start + 1;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)len);
    vint32m1_t vbest = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = start; i <= end;) {
        size_t rem = (size_t)(end - i + 1);
        size_t vl = __riscv_vsetvl_e32m1(rem);

        vint32m1_t v0 = __riscv_vle32_v_i32m1(base + i, vl);
        vint32m1_t v1 = __riscv_vle32_v_i32m1(base + i + 1, vl);
        vint32m1_t v1n = __riscv_vmul_vx_i32m1(v1, (int32_t)-1, vl);
        vint32m1_t vd = __riscv_vadd_vv_i32m1(v0, v1n, vl);

        vbest = __riscv_vmax_vv_i32m1(vbest, vd, vl);
        i += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vmaxv = __riscv_vredmax_vs_i32m1_i32m1(vbest, vzero, vlmax);
    int32_t maxd = 0;
    __riscv_vse32_v_i32m1(&maxd, vmaxv, 1);

    vuint32m1_t vbest_idx = __riscv_vmv_v_x_u32m1((uint32_t)nin, vlmax);

    for (int i = start; i <= end;) {
        size_t rem = (size_t)(end - i + 1);
        size_t vl = __riscv_vsetvl_e32m1(rem);

        vint32m1_t v0 = __riscv_vle32_v_i32m1(base + i, vl);
        vint32m1_t v1 = __riscv_vle32_v_i32m1(base + i + 1, vl);
        vint32m1_t v1n = __riscv_vmul_vx_i32m1(v1, (int32_t)-1, vl);
        vint32m1_t vd = __riscv_vadd_vv_i32m1(v0, v1n, vl);

        vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vd, maxd, vl);
        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vidx = __riscv_vadd_vx_u32m1(vid, (uint32_t)(i + 1), vl);

        vuint32m1_t vzero_u = __riscv_vmv_v_x_u32m1(0, vl);
        vuint32m1_t vidx_masked = __riscv_vmerge_vvm_u32m1(vzero_u, vidx, meq, vl);
        vbest_idx = __riscv_vmaxu_vv_u32m1(vbest_idx, vidx_masked, vl);

        i += (int)vl;
    }

    vuint32m1_t vinit = __riscv_vmv_v_x_u32m1((uint32_t)nin, vlmax);
    vuint32m1_t vmaxidx = __riscv_vredmaxu_vs_u32m1_u32m1(vbest_idx, vinit, vlmax);
    uint32_t best = (uint32_t)nin;
    __riscv_vse32_v_u32m1(&best, vmaxidx, 1);

    return (int)best;
}
