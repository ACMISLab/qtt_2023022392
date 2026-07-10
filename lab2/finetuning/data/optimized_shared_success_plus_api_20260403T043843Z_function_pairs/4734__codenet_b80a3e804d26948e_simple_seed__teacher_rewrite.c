/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4734
 * Dataset record id: teacher::codenet_b80a3e804d26948e_simple_seed::grounded_direct_v1
 * sample_id: codenet_b80a3e804d26948e_simple_seed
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
int grid_distance_simple(const char *b, int h, int w, int start, int target, int *dist) {
    int n = h * w;
    int i = 0;
    while (i < n) {
        dist[i] = -1;
        i++;
    }
    int x = start / w;
    int y = start % w;
    int tx = target / w;
    int ty = target % w;
    int d = 0;
    while (x != tx || y != ty) {
        int idx = x * w + y;
        dist[idx] = d;
        if (b[idx] == 'X') return -1;
        x += (x < tx) - (x > tx);
        y += (y < ty) - (y > ty);
        d++;
        if (d > n) return -1;
    }
    dist[target] = d;
    return dist[target];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int grid_distance_simple(const char *b, int h, int w, int start, int target, int *dist)
{
    int n = h * w;
    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(n - i));
        vint32m8_t vneg1 = __riscv_vmv_v_x_i32m8(-1, vl);
        __riscv_vse32_v_i32m8((int32_t *)(dist + i), vneg1, vl);
        i += (int)vl;
    }

    int x = start / w;
    int y = start % w;
    int tx = target / w;
    int ty = target % w;
    int d = 0;
    while (x != tx || y != ty) {
        int idx = x * w + y;
        dist[idx] = d;
        if (b[idx] == 'X') return -1;
        x += (x < tx) - (x > tx);
        y += (y < ty) - (y > ty);
        d++;
        if (d > n) return -1;
    }
    dist[target] = d;
    return dist[target];
}
