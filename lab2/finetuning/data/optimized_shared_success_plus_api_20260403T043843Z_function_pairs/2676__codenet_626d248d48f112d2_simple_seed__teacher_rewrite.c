/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2676
 * Dataset record id: teacher::codenet_626d248d48f112d2_simple_seed::grounded_direct_v1
 * sample_id: codenet_626d248d48f112d2_simple_seed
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
int init_visited_simple(const unsigned char *map, int *visited, int w, int h, const int *cheese, int in) {
    int goal = cheese[in];
    int total = w * h;
    for (int idx = 0; idx < total; ++idx) {
        if (map[idx] == 0) {
            visited[idx] = -1;
        } else {
            visited[idx] = 1000000000;
        }
    }
    return goal;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int init_visited_simple(const unsigned char *map, int *visited, int w, int h, const int *cheese, int in) {
    int goal = cheese[in];
    int total = w * h;

    int idx = 0;
    while (idx < total) {
        unsigned char cur = map[idx];
        int run_end = idx + 1;

        if (cur == 0) {
            while (run_end < total && map[run_end] == 0) {
                ++run_end;
            }
            int remaining = run_end - idx;
            int32_t *dst = (int32_t *)(visited + idx);
            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                vint32m1_t vout = __riscv_vmv_v_x_i32m1(-1, vl);
                __riscv_vse32_v_i32m1(dst, vout, vl);
                dst += vl;
                remaining -= (int)vl;
            }
        } else {
            while (run_end < total && map[run_end] != 0) {
                ++run_end;
            }
            int remaining = run_end - idx;
            int32_t *dst = (int32_t *)(visited + idx);
            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                vint32m1_t vout = __riscv_vmv_v_x_i32m1(1000000000, vl);
                __riscv_vse32_v_i32m1(dst, vout, vl);
                dst += vl;
                remaining -= (int)vl;
            }
        }

        idx = run_end;
    }

    return goal;
}
