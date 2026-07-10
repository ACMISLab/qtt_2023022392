/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0775
 * Dataset record id: teacher::codenet_0f928a8dea8e115d_simple_seed::grounded_direct_v1
 * sample_id: codenet_0f928a8dea8e115d_simple_seed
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
int relax_and_sum_distances(int V, int E, const int *src, const int *dst, const int *w, int *d) {
    int result = 0;
    for (int iter = 0; iter < V - 1; ++iter) {
        int update = 0;
        for (int e = 0; e < E; ++e) {
            int u = src[e];
            int v = dst[e];
            int cand = d[u] + w[e];
            if (cand < d[v]) {
                d[v] = cand;
                update = 1;
            }
        }
        if (!update) break;
    }
    for (int i = 0; i < V; ++i) {
        result += d[i];
    }
    return result;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int relax_and_sum_distances(int V, int E, const int *src, const int *dst, const int *w, int *d)
{
    int result = 0;

    for (int iter = 0; iter < V - 1; ++iter) {
        int update = 0;
        for (int e = 0; e < E; ++e) {
            int u = src[e];
            int v = dst[e];
            int cand = d[u] + w[e];
            if (cand < d[v]) {
                d[v] = cand;
                update = 1;
            }
        }
        if (!update)
            break;
    }

    if (V <= 0)
        return 0;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    if (vlmax == 0) {
        for (int i = 0; i < V; ++i)
            result += d[i];
        return result;
    }

    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < V; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(V - i));
        vint32m1_t vd = __riscv_vle32_v_i32m1((const int32_t *)(d + i), vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vd, vl);
        i += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    result = __riscv_vmv_x_s_i32m1_i32(vred);

    return result;
}
