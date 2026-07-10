/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6978
 * Dataset record id: teacher::codenet_9bc801954cb80cb6_simple_seed::grounded_direct_v1
 * sample_id: codenet_9bc801954cb80cb6_simple_seed
 * split: val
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
void relax_edges(int v, int degree, const int *to, const int *cost, int *d)
{
    int base = d[v];
    for (int i = 0; i < degree; ++i) {
        int t = to[i];
        int nd = base + cost[i];
        if (d[t] > nd) {
            d[t] = nd;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void relax_edges(int v, int degree, const int *to, const int *cost, int *d)
{
    int base = d[v];
    int i = 0;
    while (i < degree) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(degree - i));

        vuint32m1_t vto = __riscv_vle32_v_u32m1((const uint32_t *)(to + i), vl);
        vint32m1_t vcost = __riscv_vle32_v_i32m1((const int32_t *)(cost + i), vl);
        vint32m1_t vnd = __riscv_vadd_vx_i32m1(vcost, base, vl);

        vuint32m1_t bidx = __riscv_vsll_vx_u32m1(vto, 2, vl);
        vint32m1_t vold = __riscv_vloxei32_v_i32m1((const int32_t *)d, bidx, vl);
        vbool32_t m = __riscv_vmsgt_vv_i32m1_b32(vold, vnd, vl);
        __riscv_vsoxei32_v_i32m1_m(m, (int32_t *)d, bidx, vnd, vl);

        i += (int)vl;
    }
}
