/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3042
 * Dataset record id: teacher::codenet_715ac2a73e08b079_simple_seed::grounded_direct_v1
 * sample_id: codenet_715ac2a73e08b079_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: mat2d_int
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
int update_cost_from_u(int n, int u, int cost[n], const int d[n][n]) {
    int allcost = 0;
    int base = cost[u];
    allcost += base;
    for (int i = 0; i < n; i++) {
        int candidate = base + d[u][i];
        cost[i] = cost[i] > candidate ? candidate : cost[i];
    }
    return allcost;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int update_cost_from_u(int n, int u, int cost[n], const int d[n][n])
{
    int allcost = 0;
    int base = cost[u];
    allcost += base;

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vold = __riscv_vle32_v_i32m1((const int32_t *)&cost[i], vl);
        vint32m1_t vd = __riscv_vle32_v_i32m1((const int32_t *)&d[u][i], vl);
        vint32m1_t vcand = __riscv_vadd_vx_i32m1(vd, (int32_t)base, vl);
        vint32m1_t vnew = __riscv_vmin_vv_i32m1(vold, vcand, vl);
        __riscv_vse32_v_i32m1((int32_t *)&cost[i], vnew, vl);

        i += (int)vl;
    }

    return allcost;
}
