/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2870
 * Dataset record id: teacher::codenet_698c05d09b3b9c61_simple_seed::grounded_direct_v1
 * sample_id: codenet_698c05d09b3b9c61_simple_seed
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
int init_grid_and_get_gy(const int *nezumi_y, int i, int h, int w, int *d, int first)
{
    int gy = nezumi_y[i];
    int n = h * w;
    for (int idx = 0; idx < n; ++idx) {
        d[idx] = first;
    }
    return gy;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int init_grid_and_get_gy(const int *nezumi_y, int i, int h, int w, int *d, int first)
{
    int gy = nezumi_y[i];
    int n = h * w;

    if (n > 0) {
        size_t idx = 0;
        const size_t nn = (size_t)n;
        while (idx < nn) {
            size_t vl = __riscv_vsetvl_e32m8(nn - idx);
            vint32m8_t vfirst = __riscv_vmv_v_x_i32m8((int32_t)first, vl);
            __riscv_vse32_v_i32m8((int32_t *)d + idx, vfirst, vl);
            idx += vl;
        }
    }

    return gy;
}
