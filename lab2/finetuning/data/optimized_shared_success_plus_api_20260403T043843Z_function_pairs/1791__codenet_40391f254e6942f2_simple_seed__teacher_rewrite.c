/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1791
 * Dataset record id: teacher::codenet_40391f254e6942f2_simple_seed::grounded_direct_v1
 * sample_id: codenet_40391f254e6942f2_simple_seed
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
void init_vis_from_map(int m, int a, const int *map, int *vis, int *visit)
{
    int i;
    for (i = 0; i < m; i++) {
        visit[i] = 0;
        vis[i] = map[a * m + i];
    }
    visit[a] = 1;
    for (i = 0; i < m; i++) {
        if (vis[i] < 0) {
            vis[i] = 0;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init_vis_from_map(int m, int a, const int *map, int *vis, int *visit)
{
    int i = 0;
    int base = a * m;

    for (; i < m; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(m - i));
        vint32m1_t vmap = __riscv_vle32_v_i32m1((const int32_t *)map + base + i, vl);
        __riscv_vse32_v_i32m1((int32_t *)vis + i, vmap, vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)visit + i, vzero, vl);
        i += (int)vl;
    }

    visit[a] = 1;

    for (i = 0; i < m; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(m - i));
        vint32m1_t vvis = __riscv_vle32_v_i32m1((const int32_t *)vis + i, vl);
        vvis = __riscv_vmax_vx_i32m1(vvis, 0, vl);
        __riscv_vse32_v_i32m1((int32_t *)vis + i, vvis, vl);
        i += (int)vl;
    }
}
