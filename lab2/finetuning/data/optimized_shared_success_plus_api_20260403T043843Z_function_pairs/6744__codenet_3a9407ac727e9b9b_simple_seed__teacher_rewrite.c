/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6744
 * Dataset record id: teacher::codenet_3a9407ac727e9b9b_simple_seed::grounded_direct_v1
 * sample_id: codenet_3a9407ac727e9b9b_simple_seed
 * split: val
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
int dfsAll(int rem, const int *restrict v, int v_len, int *restrict dpAll) {
    const int INF = 2147483647;
    if (dpAll[rem] != INF) {
        return dpAll[rem];
    }

    int res = INF;
    for (int i = 0; i < v_len && v[i] <= rem; ++i) {
        int tmp = dpAll[rem - v[i]];
        int cand = (tmp == INF) ? INF : (tmp + 1);
        res = (cand < res) ? cand : res;
    }

    dpAll[rem] = res;
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int dfsAll(int rem, const int *restrict v, int v_len, int *restrict dpAll)
{
    #include <stddef.h>
    #include <stdint.h>
    #include <riscv_vector.h>

    const int INF = 2147483647;
    if (dpAll[rem] != INF) {
        return dpAll[rem];
    }

    int n = 0;
    while (n < v_len && v[n] <= rem) ++n;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vbest = __riscv_vmv_v_x_i32m1((int32_t)INF, vlmax);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vv = __riscv_vle32_v_i32m1((const int32_t *)(v + i), vl);
        vint32m1_t vrem = __riscv_vmv_v_x_i32m1((int32_t)rem, vl);
        vint32m1_t vidx = __riscv_vsub_vv_i32m1(vrem, vv, vl);

        vuint32m1_t vbyte = __riscv_vreinterpret_v_i32m1_u32m1(vidx);
        vbyte = __riscv_vsll_vx_u32m1(vbyte, 2, vl);
        vint32m1_t vtmp = __riscv_vloxei32_v_i32m1((const int32_t *)dpAll, vbyte, vl);

        vbool32_t is_inf = __riscv_vmseq_vx_i32m1_b32(vtmp, (int32_t)INF, vl);
        vint32m1_t vcand = __riscv_vadd_vx_i32m1(vtmp, 1, vl);
        vint32m1_t vinf = __riscv_vmv_v_x_i32m1((int32_t)INF, vl);
        vcand = __riscv_vmerge_vvm_i32m1(vcand, vinf, is_inf, vl);

        vbest = __riscv_vmin_vv_i32m1(vbest, vcand, vl);
        i += (int)vl;
    }

    size_t vlr = __riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vinit = __riscv_vmv_v_x_i32m1((int32_t)INF, vlr);
    vint32m1_t vred = __riscv_vredmin_vs_i32m1_i32m1(vbest, vinit, vlr);
    int32_t res32 = INF;
    __riscv_vse32_v_i32m1(&res32, vred, 1);

    dpAll[rem] = (int)res32;
    return (int)res32;
}
