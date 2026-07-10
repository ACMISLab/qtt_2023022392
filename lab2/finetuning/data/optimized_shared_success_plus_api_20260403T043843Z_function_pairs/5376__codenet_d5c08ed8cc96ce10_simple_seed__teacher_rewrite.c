/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5376
 * Dataset record id: teacher::codenet_d5c08ed8cc96ce10_simple_seed::grounded_direct_v1
 * sample_id: codenet_d5c08ed8cc96ce10_simple_seed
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
int dijkstra(int s, int g, int n, int *v, int *visit, int inf) {
    for (int i = 0; i < n; i++) {
        v[i] = inf;
        visit[i] = 0;
    }
    v[s] = 0;
    return v[g];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int dijkstra(int s, int g, int n, int *v, int *visit, int inf)
{
    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vinf = __riscv_vmv_v_x_i32m1((int32_t)inf, vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(v + i), vinf, vl);
        __riscv_vse32_v_i32m1((int32_t *)(visit + i), vzero, vl);
        i += (int)vl;
    }
    v[s] = 0;
    return v[g];
}
