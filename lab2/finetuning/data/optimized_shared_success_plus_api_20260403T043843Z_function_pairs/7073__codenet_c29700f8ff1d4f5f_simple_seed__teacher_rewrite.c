/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7073
 * Dataset record id: teacher::codenet_c29700f8ff1d4f5f_simple_seed::grounded_direct_v1
 * sample_id: codenet_c29700f8ff1d4f5f_simple_seed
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
_Bool bellman_ford(int s, int V, int INF, int *d) {
    for (int i = 0; i < V; ++i) {
        d[i] = INF;
    }
    d[s] = 0;
    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
_Bool bellman_ford(int s, int V, int INF, int *d)
{
    if (V > 0) {
        size_t i = 0;
        while (i < (size_t)V) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)V - i);
            vint32m8_t v_inf = __riscv_vmv_v_x_i32m8((int32_t)INF, vl);
            __riscv_vse32_v_i32m8((int32_t *)d + i, v_inf, vl);
            i += vl;
        }
    }
    d[s] = 0;
    return 0;
}
