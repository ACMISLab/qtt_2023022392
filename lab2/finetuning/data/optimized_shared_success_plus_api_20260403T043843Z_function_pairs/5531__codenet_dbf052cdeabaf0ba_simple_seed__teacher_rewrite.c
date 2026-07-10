/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5531
 * Dataset record id: teacher::codenet_dbf052cdeabaf0ba_simple_seed::grounded_direct_v1
 * sample_id: codenet_dbf052cdeabaf0ba_simple_seed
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
void dijkstra_simple(int townnum, const int Field[townnum][townnum], int dis[townnum], int used[townnum]) {
    for (int step = 0; step < townnum; step++) {
        int town = -1;
        for (int i = 0; i < townnum; i++) {
            if (!used[i] && (town == -1 || dis[i] < dis[town])) {
                town = i;
            }
        }
        if (town == -1) {
            break;
        }
        used[town] = 1;
        for (int i = 0; i < townnum; i++) {
            if (dis[i] > dis[town] + Field[town][i]) {
                dis[i] = dis[town] + Field[town][i];
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void dijkstra_simple(int townnum, const int Field[townnum][townnum], int dis[townnum], int used[townnum])
{
    for (int step = 0; step < townnum; step++) {
        const int32_t inf = (int32_t)0x7fffffff;

        size_t vlmax = __riscv_vsetvl_e32m1((size_t)townnum);
        vint32m1_t vmin = __riscv_vmv_v_x_i32m1(inf, vlmax);

        int i = 0;
        while (i < townnum) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(townnum - i));
            vint32m1_t vused = __riscv_vle32_v_i32m1((const int32_t *)(used + i), vl);
            vbool32_t mask_unused = __riscv_vmseq_vx_i32m1_b32(vused, 0, vl);
            vint32m1_t vdis = __riscv_vle32_v_i32m1((const int32_t *)(dis + i), vl);
            vmin = __riscv_vmin_vv_i32m1_m(mask_unused, vmin, vdis, vl);
            i += (int)vl;
        }

        vint32m1_t vinit = __riscv_vmv_v_x_i32m1(inf, vlmax);
        vint32m1_t vred = __riscv_vredmin_vs_i32m1_i32m1(vmin, vinit, vlmax);
        const int minval = (int)__riscv_vmv_x_s_i32m1_i32(vred);

        int town = -1;
        for (int j = 0; j < townnum; j++) {
            if (!used[j] && dis[j] == minval) {
                town = j;
                break;
            }
        }
        if (town == -1) {
            break;
        }

        used[town] = 1;

        const int32_t dis_town = (int32_t)dis[town];
        const int32_t *field_row = (const int32_t *)&Field[town][0];

        i = 0;
        while (i < townnum) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(townnum - i));

            vint32m1_t vdis = __riscv_vle32_v_i32m1((const int32_t *)(dis + i), vl);
            vint32m1_t vfield = __riscv_vle32_v_i32m1(field_row + i, vl);
            vint32m1_t vcand = __riscv_vadd_vx_i32m1(vfield, dis_town, vl);
            vbool32_t mask_gt = __riscv_vmsgt_vv_i32m1_b32(vdis, vcand, vl);
            __riscv_vse32_v_i32m1_m(mask_gt, (int32_t *)(dis + i), vcand, vl);

            i += (int)vl;
        }
    }
}
