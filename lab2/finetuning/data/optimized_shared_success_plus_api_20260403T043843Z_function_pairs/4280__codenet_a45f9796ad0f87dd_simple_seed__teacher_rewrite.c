/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4280
 * Dataset record id: teacher::codenet_a45f9796ad0f87dd_simple_seed::grounded_direct_v1
 * sample_id: codenet_a45f9796ad0f87dd_simple_seed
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
int relax_row_and_sum(int m, int next, int *visit, int *vis, const int *map)
{
    int j;
    int base = next * m;
    int sum = 0;
    visit[next] = 1;
    for (j = 0; j < m; j++) {
        if (!visit[j] && vis[j] > vis[next] + map[base + j]) {
            vis[j] = vis[next] + map[base + j];
        }
        sum += vis[j];
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int relax_row_and_sum(int m, int next, int *visit, int *vis, const int *map)
{
    int base = next * m;
    int vis_next = vis[next];
    const int *map_row = map + base;

    visit[next] = 1;

    for (int j = 0; j < m;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(m - j));

        vint32m1_t vvisit = __riscv_vle32_v_i32m1((const int32_t *)(visit + j), vl);
        vbool32_t m_not_visited = __riscv_vmseq_vx_i32m1_b32(vvisit, 0, vl);

        vint32m1_t vvis = __riscv_vle32_v_i32m1((const int32_t *)(vis + j), vl);
        vint32m1_t vmap = __riscv_vle32_v_i32m1((const int32_t *)(map_row + j), vl);
        vint32m1_t vcand = __riscv_vadd_vx_i32m1(vmap, (int32_t)vis_next, vl);
        vint32m1_t vmin = __riscv_vmin_vv_i32m1(vvis, vcand, vl);
        __riscv_vse32_v_i32m1_m(m_not_visited, (int32_t *)(vis + j), vmin, vl);

        j += (int)vl;
    }

    size_t vl = __riscv_vsetvl_e32m1((size_t)m);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);
    int j = 0;
    int j_end = m - (m % (int)vl);
    for (; j < j_end; j += (int)vl) {
        vint32m1_t vvis = __riscv_vle32_v_i32m1((const int32_t *)(vis + j), vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vvis, vl);
    }
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, __riscv_vmv_v_x_i32m1(0, vl), vl);
    int32_t sum32;
    __riscv_vse32_v_i32m1(&sum32, vred, 1);
    int sum = (int)sum32;
    for (; j < m; ++j) {
        sum += vis[j];
    }

    return sum;
}
