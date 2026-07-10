/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4866
 * Dataset record id: teacher::codenet_be8c83a370ca174f_simple_seed::grounded_direct_v1
 * sample_id: codenet_be8c83a370ca174f_simple_seed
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
int bfs(int a, int b, const int *s, int n, int *q, int *vis) {
    int head = 0;
    int tail = 0;
    int i;

    if (a < 0 || a >= n || b < 0 || b >= n) {
        return 0;
    }

    q[tail++] = s[a];
    for (i = 0; i < n; ++i) {
        vis[i] = 0;
    }

    while (head < tail) {
        int u = q[head++];
        if (u == b) {
            return 1;
        }
        if (u >= 0 && u < n && !vis[u]) {
            vis[u] = 1;
            if (tail < n) {
                q[tail++] = s[u];
            }
        }
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int bfs(int a, int b, const int *s, int n, int *q, int *vis)
{
    int head = 0;
    int tail = 0;

    if (a < 0 || a >= n || b < 0 || b >= n) {
        return 0;
    }

    q[tail++] = s[a];

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(n - i));
        vint32m8_t vz = __riscv_vmv_v_x_i32m8(0, vl);
        __riscv_vse32_v_i32m8((int32_t *)(vis + i), vz, vl);
        i += (int)vl;
    }

    while (head < tail) {
        int u = q[head++];
        if (u == b) {
            return 1;
        }
        if (u >= 0 && u < n && !vis[u]) {
            vis[u] = 1;
            if (tail < n) {
                q[tail++] = s[u];
            }
        }
    }

    return 0;
}
