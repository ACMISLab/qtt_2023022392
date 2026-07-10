/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7069
 * Dataset record id: teacher::codenet_c152866d4b7e4aa4_simple_seed::grounded_direct_v1
 * sample_id: codenet_c152866d4b7e4aa4_simple_seed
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
void init_cost_and_visited(int n, int start, int inf, int *cost, _Bool *visited)
{
    for (int i = 0; i < n; i++) {
        visited[i] = 0;
        cost[i] = inf;
    }
    cost[start] = 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init_cost_and_visited(int n, int start, int inf, int *cost, _Bool *visited)
{
    int i = 0;
    while (i < n) {
        size_t vl32 = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vinf = __riscv_vmv_v_x_i32m1((int32_t)inf, vl32);
        __riscv_vse32_v_i32m1((int32_t *)(cost + i), vinf, vl32);

        size_t vl8 = __riscv_vsetvl_e8m1(vl32);
        vuint8m1_t vzero = __riscv_vmv_v_x_u8m1(0, vl8);
        __riscv_vse8_v_u8m1((uint8_t *)(visited + i), vzero, vl8);

        i += (int)vl32;
    }

    cost[start] = 0;
}
