/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4741
 * Dataset record id: teacher::codenet_b860eddbf0109967_simple_seed::grounded_direct_v1
 * sample_id: codenet_b860eddbf0109967_simple_seed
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
int dijkstra_sum_simple(int townnum, int start, const int *field, int *dis, int *used, int inf) {
    int sum = 0;
    dis[start] = 0;
    while (1) {
        int town = -1;
        for (int i = 0; i < townnum; i++) {
            if (!used[i] && (town == -1 || dis[i] < dis[town])) {
                town = i;
            }
        }
        if (town == -1 || dis[town] == inf) {
            break;
        }
        used[town] = 1;
        sum += dis[town];
        for (int i = 0; i < townnum; i++) {
            int w = field[town * townnum + i];
            if (dis[i] > dis[town] + w) {
                dis[i] = dis[town] + w;
            }
        }
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int dijkstra_sum_simple(int townnum, int start, const int *field, int *dis, int *used, int inf)
{
    int sum = 0;
    dis[start] = 0;

    while (1) {
        int town = -1;
        for (int i = 0; i < townnum; i++) {
            if (!used[i] && (town == -1 || dis[i] < dis[town])) {
                town = i;
            }
        }
        if (town == -1 || dis[town] == inf) {
            break;
        }

        used[town] = 1;
        sum += dis[town];

        const int dis_town = dis[town];
        const int *row = field + town * townnum;

        for (int i = 0; i < townnum; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(townnum - i));
            vint32m1_t vw = __riscv_vle32_v_i32m1((const int32_t *)(row + i), vl);
            vint32m1_t vcand = __riscv_vadd_vx_i32m1(vw, (int32_t)dis_town, vl);
            vint32m1_t vdis = __riscv_vle32_v_i32m1((const int32_t *)(dis + i), vl);
            vint32m1_t vnew = __riscv_vmin_vv_i32m1(vdis, vcand, vl);
            __riscv_vse32_v_i32m1((int32_t *)(dis + i), vnew, vl);
            i += (int)vl;
        }
    }

    return sum;
}
