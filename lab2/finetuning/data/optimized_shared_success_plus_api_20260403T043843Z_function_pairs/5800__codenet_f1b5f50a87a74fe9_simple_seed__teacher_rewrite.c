/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5800
 * Dataset record id: teacher::codenet_f1b5f50a87a74fe9_simple_seed::grounded_direct_v1
 * sample_id: codenet_f1b5f50a87a74fe9_simple_seed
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
void init_edge_costs(int *edge_cost, int edge_count, int start_city, int inf) {
    for (int i = 0; i < edge_count; ++i) {
        edge_cost[i] = inf;
    }
    edge_cost[start_city] = 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init_edge_costs(int *edge_cost, int edge_count, int start_city, int inf)
{
    int32_t *dst = (int32_t *)edge_cost;
    int remaining = edge_count;
    while (remaining > 0) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
        __riscv_vse32_v_i32m1(dst, __riscv_vmv_v_x_i32m1((int32_t)inf, vl), vl);
        dst += vl;
        remaining -= (int)vl;
    }
    edge_cost[start_city] = 0;
}
