/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5553
 * Dataset record id: teacher::codenet_dd90783d84b8220e_simple_seed::grounded_direct_v1
 * sample_id: codenet_dd90783d84b8220e_simple_seed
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
void bfs(const int *mp, int *visited, int n) {
    for (int i = 0; i < n; ++i) {
        int can_visit = (visited[i] == 0) && (mp[i] == 1);
        visited[i] += can_visit;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void bfs(const int *mp, int *visited, int n)
{
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        const vint32m1_t vmp = __riscv_vle32_v_i32m1((const int32_t *)(mp + i), vl);
        vint32m1_t vvis = __riscv_vle32_v_i32m1((const int32_t *)(visited + i), vl);

        const vbool32_t m_vis0 = __riscv_vmseq_vx_i32m1_b32(vvis, 0, vl);
        const vbool32_t m_mp1 = __riscv_vmseq_vx_i32m1_b32(vmp, 1, vl);
        const vbool32_t m_inc = __riscv_vmand_mm_b32(m_vis0, m_mp1, vl);

        vvis = __riscv_vadd_vx_i32m1_m(m_inc, vvis, 1, vl);
        __riscv_vse32_v_i32m1((int32_t *)(visited + i), vvis, vl);

        i += (int)vl;
    }
}
