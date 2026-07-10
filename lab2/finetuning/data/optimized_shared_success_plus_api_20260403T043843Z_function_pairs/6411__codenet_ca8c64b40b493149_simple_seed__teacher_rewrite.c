/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6411
 * Dataset record id: teacher::codenet_ca8c64b40b493149_simple_seed::skeleton_first_v1
 * sample_id: codenet_ca8c64b40b493149_simple_seed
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
void mark_used_by_min_distance(int V, const int *d, int *used) {
    while (1) {
        int v = -1;
        for (int u = 0; u < V; u++) {
            if (!used[u] && (v == -1 || d[u] < d[v])) {
                v = u;
            }
        }
        if (v == -1) {
            break;
        }
        used[v] = 1;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_used_by_min_distance(int V, const int *d, int *used)
{
    (void)d;

    size_t n = (V > 0) ? (size_t)V : 0u;
    for (size_t i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1(n - i);
        const int32_t *p = (const int32_t *)(used + i);
        vint32m1_t v = __riscv_vle32_v_i32m1(p, vl);
        vbool32_t m0 = __riscv_vmseq_vx_i32m1_b32(v, 0, vl);
        vint32m1_t out = __riscv_vmerge_vxm_i32m1(v, 1, m0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(used + i), out, vl);
        i += vl;
    }
}
