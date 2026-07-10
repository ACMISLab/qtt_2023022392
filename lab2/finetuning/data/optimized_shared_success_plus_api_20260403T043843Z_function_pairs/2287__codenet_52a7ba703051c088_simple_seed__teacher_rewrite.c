/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2287
 * Dataset record id: teacher::codenet_52a7ba703051c088_simple_seed::grounded_direct_v1
 * sample_id: codenet_52a7ba703051c088_simple_seed
 * split: train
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
int find_edge_cost(const int *targets, const int *costs, int edge_count, int t) {
    for (int i = 0; i < edge_count; ++i) {
        if (targets[i] == t) {
            return costs[i];
        }
    }
    return -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_edge_cost(const int *targets, const int *costs, int edge_count, int t)
{
    if (edge_count <= 0) {
        return -1;
    }

    int i = 0;
    const int32_t tv = (int32_t)t;

    while (i < edge_count) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(edge_count - i));
        vint32m1_t vtar = __riscv_vle32_v_i32m1((const int32_t *)(targets + i), vl);
        vbool32_t m = __riscv_vmseq_vx_i32m1_b32(vtar, tv, vl);

        long idx = __riscv_vfirst_m_b32(m, vl);
        if (idx >= 0) {
            return costs[i + (int)idx];
        }

        i += (int)vl;
    }

    return -1;
}
