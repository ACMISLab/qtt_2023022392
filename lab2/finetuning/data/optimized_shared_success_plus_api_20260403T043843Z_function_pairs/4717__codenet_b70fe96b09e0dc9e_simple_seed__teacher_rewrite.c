/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4717
 * Dataset record id: teacher::codenet_b70fe96b09e0dc9e_simple_seed::grounded_direct_v1
 * sample_id: codenet_b70fe96b09e0dc9e_simple_seed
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
int relax_and_sum(int V, int v, int *d, const int *cost) {
    for (int u = 0; u <= V; ++u) {
        int candidate = d[v] + cost[v * (V + 1) + u];
        if (candidate < d[u]) {
            d[u] = candidate;
        }
    }
    int sum = 0;
    for (int j = 0; j <= V; ++j) {
        sum += d[j];
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int relax_and_sum(int V, int v, int *d, const int *cost)
{
    if (V < 0) {
        return 0;
    }

    int n = V + 1;
    ptrdiff_t base = (ptrdiff_t)v * (ptrdiff_t)n;
    const int *cost_row = cost + base;

    int dv = d[v];

    int u = 0;
    int u_end = v;
    if (u_end > n) {
        u_end = n;
    }
    while (u < u_end) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(u_end - u));
        vint32m1_t vd = __riscv_vle32_v_i32m1(d + u, vl);
        vint32m1_t vc = __riscv_vle32_v_i32m1(cost_row + u, vl);
        vint32m1_t vcand = __riscv_vadd_vx_i32m1(vc, dv, vl);
        vd = __riscv_vmin_vv_i32m1(vd, vcand, vl);
        __riscv_vse32_v_i32m1(d + u, vd, vl);
        u += (int)vl;
    }

    if (u == v && u < n) {
        int candidate = dv + cost_row[u];
        if (candidate < d[u]) {
            d[u] = candidate;
            dv = candidate;
        }
        ++u;
    }

    while (u < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - u));
        vint32m1_t vd = __riscv_vle32_v_i32m1(d + u, vl);
        vint32m1_t vc = __riscv_vle32_v_i32m1(cost_row + u, vl);
        vint32m1_t vcand = __riscv_vadd_vx_i32m1(vc, dv, vl);
        vd = __riscv_vmin_vv_i32m1(vd, vcand, vl);
        __riscv_vse32_v_i32m1(d + u, vd, vl);
        u += (int)vl;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vacc = vzero;

    for (int j = 0; j < n; j += (int)vlmax) {
        int rem = n - j;
        vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, (unsigned int)rem, vlmax);
        vint32m1_t vd = __riscv_vle32_v_i32m1_m(m, d + j, vlmax);
        vd = __riscv_vmerge_vvm_i32m1(vzero, vd, m, vlmax);
        vacc = __riscv_vadd_vv_i32m1(vacc, vd, vlmax);
    }

    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}
