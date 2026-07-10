/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5219
 * Dataset record id: teacher::codenet_ceb807693d5053f1_simple_seed::grounded_direct_v1
 * sample_id: codenet_ceb807693d5053f1_simple_seed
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
int bfs_distance_to_target(const char *grid, int n, int w, int start, int target, int *work)
{
    int h = n / w;
    int head = 0;
    int tail = 0;
    int i = 0;
    while (i < n) {
        work[i] = -1;
        i++;
    }
    work[start] = 0;
    work[n + tail++] = start;
    while (head < tail) {
        int p = work[n + head++];
        int y = p / w;
        int x = p % w;
        for (int dir = 0; dir < 4; dir++) {
            int ny = y + (dir == 0) - (dir == 1);
            int nx = x + (dir == 2) - (dir == 3);
            int np;
            if ((unsigned)ny >= (unsigned)h || (unsigned)nx >= (unsigned)w) continue;
            np = ny * w + nx;
            if (grid[np] == 'X' || work[np] != -1) continue;
            work[np] = work[p] + 1;
            if (np == target) return work[np];
            work[n + tail++] = np;
        }
    }
    return work[target];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int bfs_distance_to_target(const char *grid, int n, int w, int start, int target, int *work)
{
    int h = n / w;
    int head = 0;
    int tail = 0;

    int32_t *work32 = (int32_t *)work;
    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(n - i));
        vint32m8_t vneg1 = __riscv_vmv_v_x_i32m8(-1, vl);
        __riscv_vse32_v_i32m8(work32 + i, vneg1, vl);
        i += (int)vl;
    }

    work[start] = 0;
    work[n + tail++] = start;

    while (head < tail) {
        int p = work[n + head++];
        int y = p / w;
        int x = p % w;
        for (int dir = 0; dir < 4; dir++) {
            int ny = y + (dir == 0) - (dir == 1);
            int nx = x + (dir == 2) - (dir == 3);
            int np;
            if ((unsigned)ny >= (unsigned)h || (unsigned)nx >= (unsigned)w) continue;
            np = ny * w + nx;
            if (grid[np] == 'X' || work[np] != -1) continue;
            work[np] = work[p] + 1;
            if (np == target) return work[np];
            work[n + tail++] = np;
        }
    }

    return work[target];
}
