/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3875
 * Dataset record id: teacher::codenet_943bdb8d9ceeda0c_simple_seed::grounded_direct_v1
 * sample_id: codenet_943bdb8d9ceeda0c_simple_seed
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
void init_visited(int *visited, int h, int w, int inf) {
    for (int i = 0; i < h; ++i) {
        for (int j = 0; j < w; ++j) {
            visited[i * w + j] = inf;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init_visited(int *visited, int h, int w, int inf)
{
    if (h <= 0 || w <= 0) {
        return;
    }

    const size_t total = (size_t)h * (size_t)w;
    const size_t vlmax = __riscv_vsetvl_e32m1(total);
    const vint32m1_t vfill = __riscv_vmv_v_x_i32m1((int32_t)inf, vlmax);

    size_t idx = 0;
    while (idx < total) {
        size_t vl = total - idx;
        if (vl > vlmax) {
            vl = vlmax;
        }
        __riscv_vse32_v_i32m1((int32_t *)(visited + idx), vfill, vl);
        idx += vl;
    }
}
