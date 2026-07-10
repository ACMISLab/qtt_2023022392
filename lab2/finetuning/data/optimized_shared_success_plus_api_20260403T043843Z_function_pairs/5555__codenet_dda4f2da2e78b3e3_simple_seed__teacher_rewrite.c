/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5555
 * Dataset record id: teacher::codenet_dda4f2da2e78b3e3_simple_seed::grounded_direct_v1
 * sample_id: codenet_dda4f2da2e78b3e3_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
int bfs_seed_init(int a, int b, int h, int w, int inf, int *d) {
    int n = h * w;
    for (int idx = 0; idx < n; ++idx) {
        d[idx] = inf;
    }
    if (a < 0 || a >= w || b < 0 || b >= h) {
        return -1;
    }
    d[a * h + b] = 0;
    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int bfs_seed_init(int a, int b, int h, int w, int inf, int *d) {
    int n = h * w;
    int idx = 0;
    while (idx < n) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(n - idx));
        vint32m8_t vfill = __riscv_vmv_v_x_i32m8((int32_t)inf, vl);
        __riscv_vse32_v_i32m8((int32_t *)(d + idx), vfill, vl);
        idx += (int)vl;
    }

    if (a < 0 || a >= w || b < 0 || b >= h) {
        return -1;
    }
    d[a * h + b] = 0;
    return 0;
}
