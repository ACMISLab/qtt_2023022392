/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2586
 * Dataset record id: teacher::codenet_5db241df9eca4e0b_simple_seed::grounded_direct_v1
 * sample_id: codenet_5db241df9eca4e0b_simple_seed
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
int simple_path_distance(const char *maze, int *d, int n, int start, int goal) {
    int i = 0;
    while (i < n) {
        d[i] = -1;
        i++;
    }
    if (start < 0 || start >= n || goal < 0 || goal >= n) {
        return -1;
    }
    d[start] = 0;
    i = start;
    {
        int step = (goal >= start) ? 1 : -1;
        while (i != goal) {
            int next = i + step;
            if (next < 0 || next >= n || maze[next] == 'X') {
                return -1;
            }
            d[next] = d[i] + 1;
            i = next;
        }
    }
    return d[goal];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_path_distance(const char *maze, int *d, int n, int start, int goal)
{
    int i = 0;
    if (n > 0) {
        while (i < n) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)(n - i));
            vint32m8_t vfill = __riscv_vmv_v_x_i32m8(-1, vl);
            __riscv_vse32_v_i32m8((int32_t *)(d + i), vfill, vl);
            i += (int)vl;
        }
    }

    if (start < 0 || start >= n || goal < 0 || goal >= n) {
        return -1;
    }

    d[start] = 0;
    if (start == goal) {
        return 0;
    }
    i = start;

    {
        int step = (goal > start) ? 1 : -1;
        int dist = 0;
        while (i != goal) {
            int next = i + step;
            if (maze[next] == 'X') {
                return -1;
            }
            dist += 1;
            d[next] = dist;
            i = next;
        }
        return dist;
    }
}
