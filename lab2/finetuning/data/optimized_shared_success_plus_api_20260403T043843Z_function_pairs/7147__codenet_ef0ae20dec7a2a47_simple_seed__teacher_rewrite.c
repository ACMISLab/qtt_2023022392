/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7147
 * Dataset record id: teacher::codenet_ef0ae20dec7a2a47_simple_seed::grounded_direct_v1
 * sample_id: codenet_ef0ae20dec7a2a47_simple_seed
 * split: val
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
void init_dist_from_start(int h, int w, int inf, int start_x, int start_y, int *dist) {
    for (int i = 0; i < h; i++) {
        for (int j = 0; j < w; j++) {
            dist[i * w + j] = inf;
        }
    }
    if (start_x >= 0 && start_x < h && start_y >= 0 && start_y < w) {
        dist[start_x * w + start_y] = 0;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init_dist_from_start(int h, int w, int inf, int start_x, int start_y, int *dist)
{
    if (h > 0 && w > 0) {
        int n = h * w;
        int i = 0;
        while (i < n) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)(n - i));
            vint32m8_t v = __riscv_vmv_v_x_i32m8((int32_t)inf, vl);
            __riscv_vse32_v_i32m8((int32_t *)(dist + i), v, vl);
            i += (int)vl;
        }
    }

    if (start_x >= 0 && start_x < h && start_y >= 0 && start_y < w) {
        dist[start_x * w + start_y] = 0;
    }
}
