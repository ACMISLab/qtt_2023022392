/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3194
 * Dataset record id: teacher::codenet_78fd8fa0ad0ff465_simple_seed::grounded_direct_v1
 * sample_id: codenet_78fd8fa0ad0ff465_simple_seed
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
int consume_min_unvisited(const int *v, int *visit, int max, int inf) {
    int picked = 0;
    while (1) {
        int mn = -1;
        int min_val = inf;
        for (int i = max; i >= 0; --i) {
            if (visit[i] == 0 && v[i] < min_val) {
                min_val = v[i];
                mn = i;
            }
        }
        if (mn < 0 || min_val == inf) {
            break;
        }
        visit[mn] = 1;
        picked++;
    }
    return picked;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int consume_min_unvisited(const int *v, int *visit, int max, int inf)
{
    if (max < 0) return 0;

    int picked = 0;
    for (int i = 0; i <= max; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(max - i + 1));

        vint32m1_t vv = __riscv_vle32_v_i32m1((const int32_t *)(v + i), vl);
        vint32m1_t vis = __riscv_vle32_v_i32m1((const int32_t *)(visit + i), vl);

        vbool32_t m_unvis = __riscv_vmseq_vx_i32m1_b32(vis, 0, vl);
        vbool32_t m_ltinf = __riscv_vmslt_vx_i32m1_b32(vv, inf, vl);
        vbool32_t m_pick = __riscv_vmand_mm_b32(m_unvis, m_ltinf, vl);

        __riscv_vse32_v_i32m1_m(m_pick, (int32_t *)(visit + i),
                                __riscv_vmv_v_x_i32m1(1, vl), vl);
        picked += (int)__riscv_vcpop_m_b32(m_pick, vl);

        i += (int)vl;
    }
    return picked;
}
