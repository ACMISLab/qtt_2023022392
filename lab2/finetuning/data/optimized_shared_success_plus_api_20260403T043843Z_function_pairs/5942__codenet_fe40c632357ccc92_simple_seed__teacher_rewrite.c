/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5942
 * Dataset record id: teacher::codenet_fe40c632357ccc92_simple_seed::grounded_direct_v1
 * sample_id: codenet_fe40c632357ccc92_simple_seed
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
int relax_vertex_and_sum(int V, int v, int *d, int *vis, const int *cost) {
    int sum = 0;
    if (v == -1) return 0;
    vis[v] = 1;
    for (int u = 0; u <= V; u++) {
        int cand = d[v] + cost[v * (V + 1) + u];
        if (cand < d[u]) d[u] = cand;
        sum += d[u];
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int relax_vertex_and_sum(int V, int v, int *d, int *vis, const int *cost)
{
    if (v == -1) return 0;

    vis[v] = 1;

    if (V < 0) return 0;

    const int stride = V + 1;
    const int *row = cost + v * stride;
    const int n = stride;

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    const int dv0 = d[v];

    int i = 0;
    while (i < v) {
        const int remaining = v - i;
        size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

        vint32m1_t vd = __riscv_vle32_v_i32m1((const int32_t *)(d + i), vl);
        vint32m1_t vcost = __riscv_vle32_v_i32m1((const int32_t *)(row + i), vl);
        vint32m1_t vcand = __riscv_vadd_vx_i32m1(vcost, (int32_t)dv0, vl);

        vbool32_t m = __riscv_vmslt_vv_i32m1_b32(vcand, vd, vl);
        vint32m1_t vnewd = __riscv_vmerge_vvm_i32m1(vd, vcand, m, vl);

        __riscv_vse32_v_i32m1((int32_t *)(d + i), vnewd, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vnewd, vl);

        i += (int)vl;
    }

    int sum_v = d[v];
    {
        const int cand = dv0 + row[v];
        if (cand < sum_v) sum_v = cand;
        d[v] = sum_v;
    }

    const int dv1 = sum_v;
    for (i = v + 1; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vd = __riscv_vle32_v_i32m1((const int32_t *)(d + i), vl);
        vint32m1_t vcost = __riscv_vle32_v_i32m1((const int32_t *)(row + i), vl);
        vint32m1_t vcand = __riscv_vadd_vx_i32m1(vcost, (int32_t)dv1, vl);

        vbool32_t m = __riscv_vmslt_vv_i32m1_b32(vcand, vd, vl);
        vint32m1_t vnewd = __riscv_vmerge_vvm_i32m1(vd, vcand, m, vl);

        __riscv_vse32_v_i32m1((int32_t *)(d + i), vnewd, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vnewd, vl);

        i += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    const int sum_other = (int)__riscv_vmv_x_s_i32m1_i32(vred);

    return sum_other + sum_v;
}
