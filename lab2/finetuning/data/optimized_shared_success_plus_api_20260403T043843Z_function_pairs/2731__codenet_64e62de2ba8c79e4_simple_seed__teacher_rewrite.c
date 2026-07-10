/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2731
 * Dataset record id: teacher::codenet_64e62de2ba8c79e4_simple_seed::grounded_direct_v1
 * sample_id: codenet_64e62de2ba8c79e4_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int bfs_grid_distance_simple(const char *ma, int *t, int h, int w, int *q, const int *se) {
    int n = h * w;
    int i;
    for (i = 0; i < n; i++) t[i] = -1;
    int sy = se[0], sx = se[1], ey = se[2], ex = se[3];
    int head = 0, tail = 2;
    q[0] = sy;
    q[1] = sx;
    t[sy * w + sx] = 0;
    while (head < tail) {
        int y = q[head++];
        int x = q[head++];
        int base = y * w + x;
        if (y == ey && x == ex) break;
        for (i = 0; i < 4; i++) {
            int ny = y + (i == 0) - (i == 1);
            int nx = x + (i == 2) - (i == 3);
            int ok = (unsigned)ny < (unsigned)h && (unsigned)nx < (unsigned)w;
            int ni = ny * w + nx;
            if (ok && ma[ni] != 'X' && t[ni] == -1) {
                t[ni] = t[base] + 1;
                q[tail++] = ny;
                q[tail++] = nx;
            }
        }
    }
    return t[ey * w + ex];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int bfs_grid_distance_simple(const char *ma, int *t, int h, int w, int *q, const int *se) {
    int n = h * w;

    int idx = 0;
    while (idx < n) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(n - idx));
        vint32m8_t vneg1 = __riscv_vmv_v_x_i32m8(-1, vl);
        __riscv_vse32_v_i32m8((int32_t *)(t + idx), vneg1, vl);
        idx += (int)vl;
    }

    int sy = se[0], sx = se[1], ey = se[2], ex = se[3];
    int head = 0, tail = 2;
    q[0] = sy;
    q[1] = sx;
    t[sy * w + sx] = 0;

    while (head < tail) {
        int y = q[head++];
        int x = q[head++];
        int base = y * w + x;
        if (y == ey && x == ex) break;

        int nextd = t[base] + 1;

        int i;
        for (i = 0; i < 4; i++) {
            int ny = y + (i == 0) - (i == 1);
            int nx = x + (i == 2) - (i == 3);
            int ok = (unsigned)ny < (unsigned)h && (unsigned)nx < (unsigned)w;
            int ni = ny * w + nx;
            if (ok && ma[ni] != 'X' && t[ni] == -1) {
                t[ni] = nextd;
                q[tail++] = ny;
                q[tail++] = nx;
            }
        }
    }

    return t[ey * w + ex];
}
