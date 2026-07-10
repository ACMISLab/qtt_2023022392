/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6267
 * Dataset record id: teacher::codenet_d77968496115ada9_simple_seed::whitelist_strict_v1
 * sample_id: codenet_d77968496115ada9_simple_seed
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
void mark_by_min_distance(int V, int s, int *d, int *vis) {
    d[s] = 0;
    while (1) {
        int v = -1;
        for (int u = 0; u <= V; ++u) {
            if (!vis[u] && (v == -1 || d[u] < d[v])) {
                v = u;
            }
        }
        if (v == -1) {
            break;
        }
        vis[v] = 1;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_by_min_distance(int V, int s, int *d, int *vis)
{
    d[s] = 0;
    if (V < 0) {
        return;
    }

    int u = 0;
    int total = V + 1;
    while (u < total) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - u));
        vint32m1_t vvis = __riscv_vle32_v_i32m1((const int32_t *)(vis + u), vl);
        vbool32_t m_zero = __riscv_vmseq_vx_i32m1_b32(vvis, 0, vl);
        vint32m1_t vnew = __riscv_vmerge_vxm_i32m1(vvis, 1, m_zero, vl);
        __riscv_vse32_v_i32m1((int32_t *)(vis + u), vnew, vl);
        u += (int)vl;
    }
}
