/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0033
 * Dataset record id: seed_035_codenet_snippet_40edf8d193b18da3
 * sample_id: seed_035_codenet_snippet_40edf8d193b18da3
 * split: train
 * source: project_codenet_fp16_reverse_last300_seed_dir
 * source_origin: project_codenet_cpp1000_fp16acc32_seed_files_reverse_last300
 * profile_bucket: 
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
int seed_fn_035_codenet_snip(long long point, long long n, const int *restrict from, const int *restrict to, const _Float16 *restrict w, int m, float *restrict cost, int *restrict negative) {
    int updates = 0;
    for (long long i = 0; i < n + 1; i++) {
        cost[i] = -1.0e30f;
    }
    if (point >= 0 && point <= n) {
        cost[point] = 0.0f;
    }
    for (long long i = 0; i < n - 1; i++) {
        int changed = 0;
        for (int e = 0; e < m; e++) {
            int u = from[e];
            int v = to[e];
            if (u < 0 || u > n || v < 0 || v > n) continue;
            float passcost = (float)w[e];
            float cand = cost[u] + passcost;
            if (cost[v] < cand) {
                cost[v] = cand;
                updates++;
                changed = 1;
            }
        }
        if (!changed) break;
    }
    for (long long i = 0; i < n + 1; i++) {
        negative[i] = 0;
    }
    return updates;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int seed_fn_035_codenet_snip(long long point, long long n, const int *restrict from, const int *restrict to, const _Float16 *restrict w, int m, float *restrict cost, int *restrict negative) {
    int updates = 0;
    if (n >= 0) {
        size_t len = (size_t)(n + 1);
        for (size_t i = 0; i < len;) {
            size_t vl = __riscv_vsetvl_e32m8(len - i);
            vfloat32m8_t fill = __riscv_vfmv_v_f_f32m8(-1.0e30f, vl);
            __riscv_vse32_v_f32m8(cost + i, fill, vl);
            i += vl;
        }
    }
    if (point >= 0 && point <= n) {
        cost[point] = 0.0f;
    }
    for (long long i = 0; i < n - 1; i++) {
        int changed = 0;
        for (int e = 0; e < m; e++) {
            int u = from[e];
            int v = to[e];
            if (u < 0 || u > n || v < 0 || v > n) continue;
            float passcost = (float)w[e];
            float cand = cost[u] + passcost;
            if (cost[v] < cand) {
                cost[v] = cand;
                updates++;
                changed = 1;
            }
        }
        if (!changed) break;
    }
    if (n >= 0) {
        size_t len = (size_t)(n + 1);
        for (size_t i = 0; i < len;) {
            size_t vl = __riscv_vsetvl_e32m8(len - i);
            vint32m8_t z = __riscv_vmv_v_x_i32m8(0, vl);
            __riscv_vse32_v_i32m8((int32_t *)(negative + i), z, vl);
            i += vl;
        }
    }
    return updates;
}
