/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0677
 * Dataset record id: teacher::codenet_0780ecca00baa30b_simple_seed::grounded_direct_v1
 * sample_id: codenet_0780ecca00baa30b_simple_seed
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
int count_unsearched_neighbors(const int *a, unsigned char *issearched, int h, int w, int x, int y) {
    int cnt = 0;
    issearched[x * w + y] = 1;
    for (int i = 0; i < 4; ++i) {
        int nx = x + (i == 0) - (i == 1);
        int ny = y + (i == 2) - (i == 3);
        if (nx < 0 || ny < 0 || nx >= h || ny >= w) {
            continue;
        }
        if (a[nx * w + ny] == 1 && !issearched[nx * w + ny]) {
            cnt++;
        }
    }
    return cnt;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_unsearched_neighbors(const int *a, unsigned char *issearched, int h, int w, int x, int y)
{
    int idx0 = x * w + y;
    issearched[idx0] = 1;

    int32_t flags[4] = {0, 0, 0, 0};

    for (int i = 0; i < 4; ++i) {
        int nx = x + (i == 0) - (i == 1);
        int ny = y + (i == 2) - (i == 3);
        if (nx < 0 || ny < 0 || nx >= h || ny >= w) {
            continue;
        }
        int nidx = nx * w + ny;
        if (a[nidx] == 1 && !issearched[nidx]) {
            flags[i] = 1;
        }
    }

    size_t vl = __riscv_vsetvl_e32m1(4);
    vint32m1_t v = __riscv_vle32_v_i32m1(flags, vl);
    vint32m1_t acc = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(v, acc, vl);
    return (int)__riscv_vmv_x_s_i32m1_i32(red);
}
