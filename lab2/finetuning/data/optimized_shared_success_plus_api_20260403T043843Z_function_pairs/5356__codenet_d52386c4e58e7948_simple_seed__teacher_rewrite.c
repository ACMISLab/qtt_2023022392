/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5356
 * Dataset record id: teacher::codenet_d52386c4e58e7948_simple_seed::grounded_direct_v1
 * sample_id: codenet_d52386c4e58e7948_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: mat2d_int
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
void dijkstra_relax_all(int m, const int maps[m + 1][m + 1], int dist[m + 1], int vis[m + 1])
{
    for (int i = 0; i <= m; i++) {
        int index = -1;
        int Min = 0x3f3f3f3f;
        for (int j = 0; j <= m; j++) {
            if (!vis[j] && dist[j] < Min) {
                Min = dist[j];
                index = j;
            }
        }
        if (index == -1) continue;
        vis[index] = 1;
        for (int j = 0; j <= m; j++) {
            if (!vis[j] && dist[j] > Min + maps[index][j])
                dist[j] = Min + maps[index][j];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void dijkstra_relax_all(int m, const int maps[m + 1][m + 1], int dist[m + 1], int vis[m + 1])
{
    const int n = m + 1;
    const int32_t INF = (int32_t)0x3f3f3f3f;
    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);

    for (int i = 0; i <= m; i++) {
        vint32m1_t vmin_acc = __riscv_vmv_v_x_i32m1(INF, vlmax);

        for (int j = 0; j < n; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));

            vint32m1_t vdist = __riscv_vle32_v_i32m1((const int32_t *)(dist + j), vl);
            vint32m1_t vvis = __riscv_vle32_v_i32m1((const int32_t *)(vis + j), vl);
            vbool32_t munvis = __riscv_vmseq_vx_i32m1_b32(vvis, 0, vl);
            vbool32_t mvis = __riscv_vmnot_m_b32(munvis, vl);
            vint32m1_t vmasked = __riscv_vmerge_vxm_i32m1(vdist, INF, mvis, vl);

            vmin_acc = __riscv_vmin_vv_i32m1(vmin_acc, vmasked, vl);
            j += (int)vl;
        }

        vint32m1_t vinit = __riscv_vmv_v_x_i32m1(INF, vlmax);
        vint32m1_t vmin = __riscv_vredmin_vs_i32m1_i32m1(vmin_acc, vinit, vlmax);
        int32_t min_tmp;
        __riscv_vse32_v_i32m1(&min_tmp, vmin, 1);
        int Min = (int)min_tmp;

        if (Min == (int)INF) continue;

        int index = -1;
        for (int j = 0; j < n; j++) {
            if (!vis[j] && dist[j] == Min) {
                index = j;
                break;
            }
        }
        if (index < 0) continue;

        vis[index] = 1;

        for (int j = 0; j < n; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));

            vint32m1_t vdist = __riscv_vle32_v_i32m1((const int32_t *)(dist + j), vl);
            vint32m1_t vvis = __riscv_vle32_v_i32m1((const int32_t *)(vis + j), vl);
            vbool32_t munvis = __riscv_vmseq_vx_i32m1_b32(vvis, 0, vl);

            vint32m1_t vmap = __riscv_vle32_v_i32m1((const int32_t *)&maps[index][j], vl);
            vint32m1_t vcand = __riscv_vadd_vx_i32m1(vmap, (int32_t)Min, vl);
            vbool32_t mbetter = __riscv_vmslt_vv_i32m1_b32(vcand, vdist, vl);
            vbool32_t mupd = __riscv_vmand_mm_b32(munvis, mbetter, vl);

            __riscv_vse32_v_i32m1_m(mupd, (int32_t *)(dist + j), vcand, vl);
            j += (int)vl;
        }
    }
}
