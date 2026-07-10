/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0796
 * Dataset record id: teacher::codenet_10cc6e60d853ce6d_simple_seed::grounded_direct_v1
 * sample_id: codenet_10cc6e60d853ce6d_simple_seed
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
void dijkstra_dense(int v, int s, const int *g, int *d, int *used) {
    d[s] = 0;
    while (1) {
        int i = -1;
        for (int j = 0; j < v; ++j) {
            if (!used[j] && (i == -1 || d[j] < d[i])) {
                i = j;
            }
        }
        if (i == -1) {
            break;
        }
        used[i] = 1;
        for (int j = 0; j < v; ++j) {
            int nd = d[i] + g[i * v + j];
            if (nd < d[j]) {
                d[j] = nd;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void dijkstra_dense(int v, int s, const int *g, int *d, int *used)
{
    d[s] = 0;
    while (1) {
        int i = -1;
        for (int j = 0; j < v; ++j) {
            if (!used[j] && (i == -1 || d[j] < d[i])) {
                i = j;
            }
        }
        if (i == -1) {
            break;
        }
        used[i] = 1;

        int32_t di = (int32_t)d[i];
        const int32_t *gi = (const int32_t *)g + (size_t)i * (size_t)v;

        int j = 0;
        while (j < v) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(v - j));
            vint32m1_t vg = __riscv_vle32_v_i32m1(gi + j, vl);
            vint32m1_t vd = __riscv_vle32_v_i32m1((const int32_t *)(d + j), vl);
            vint32m1_t vnd = __riscv_vadd_vx_i32m1(vg, di, vl);
            vint32m1_t vnew = __riscv_vmin_vv_i32m1(vd, vnd, vl);
            __riscv_vse32_v_i32m1((int32_t *)(d + j), vnew, vl);
            j += (int)vl;
        }
    }
}
