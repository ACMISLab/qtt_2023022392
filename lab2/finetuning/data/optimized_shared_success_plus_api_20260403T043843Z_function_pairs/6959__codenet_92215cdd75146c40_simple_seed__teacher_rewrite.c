/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6959
 * Dataset record id: teacher::codenet_92215cdd75146c40_simple_seed::grounded_direct_v1
 * sample_id: codenet_92215cdd75146c40_simple_seed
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
int compute_cost(const int *edge_cost, int max_city) {
    int cost = 0;
    for (int i = 0; i <= max_city; ++i) {
        cost += edge_cost[i];
    }
    return cost;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_cost(const int *edge_cost, int max_city)
{
    if (max_city < 0) {
        return 0;
    }

    const size_t n = (size_t)max_city + 1u;
    const int32_t *p = (const int32_t *)edge_cost;

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (size_t i = 0; i < n; ) {
        const size_t vl = __riscv_vsetvl_e32m1(n - i);
        const vint32m1_t v = __riscv_vle32_v_i32m1(p + i, vl);
        vsum = __riscv_vadd_vv_i32m1(vsum, v, vl);
        i += vl;
    }

    const vint32m1_t acc0 = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vsum, acc0, vlmax);
    int32_t tmp[1];
    const size_t vl1 = __riscv_vsetvl_e32m1(1);
    __riscv_vse32_v_i32m1(tmp, red, vl1);
    return (int)tmp[0];
}
