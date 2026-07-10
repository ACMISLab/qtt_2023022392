/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1498
 * Dataset record id: teacher::codenet_35b087b0df61991e_simple_seed::grounded_direct_v1
 * sample_id: codenet_35b087b0df61991e_simple_seed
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
void bfs_seed_reset(int *d, int h, int w, int sx, int sy) {
    int cols = w + 1;
    int offset = cols;
    int total = h * cols;
    int i;
    for (i = 0; i < total; ++i) {
        d[offset + i] = 1000000000;
    }
    d[sx * cols + sy] = 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void bfs_seed_reset(int *d, int h, int w, int sx, int sy)
{
    int cols = w + 1;
    int offset = cols;
    int total = h * cols;

    if (total > 0) {
        int32_t *p = (int32_t *)(d + offset);
        size_t n = (size_t)total;
        const int32_t inf = (int32_t)1000000000;
        do {
            size_t vl = __riscv_vsetvl_e32m1(n);
            __riscv_vse32_v_i32m1(p, __riscv_vmv_v_x_i32m1(inf, vl), vl);
            p += vl;
            n -= vl;
        } while (n);
    }

    d[sx * cols + sy] = 0;
}
