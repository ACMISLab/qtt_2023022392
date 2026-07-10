/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0686
 * Dataset record id: teacher::codenet_08655632cc4f8fef_simple_seed::grounded_direct_v1
 * sample_id: codenet_08655632cc4f8fef_simple_seed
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
void init_distance_grid(int *dis, int h, int w, int inf, int start) {
    int n = h * w;
    for (int i = 0; i < n; ++i) {
        dis[i] = inf;
    }
    if (start >= 0 && start < n) {
        dis[start] = 0;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init_distance_grid(int *dis, int h, int w, int inf, int start)
{
    int n = h * w;

    if (n > 0) {
        int32_t *p = (int32_t *)dis;
        size_t i = 0;
        size_t nn = (size_t)n;
        while (i < nn) {
            size_t vl = __riscv_vsetvl_e32m8(nn - i);
            vint32m8_t v = __riscv_vmv_v_x_i32m8((int32_t)inf, vl);
            __riscv_vse32_v_i32m8(p + i, v, vl);
            i += vl;
        }
    }

    if (start >= 0 && start < n) {
        dis[start] = 0;
    }
}
