/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3777
 * Dataset record id: teacher::codenet_9143d9ac6db2a62e_simple_seed::grounded_direct_v1
 * sample_id: codenet_9143d9ac6db2a62e_simple_seed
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
int init_dist_and_push(int *d, int h, int w, int s, int *q) {
    int total = h * w;
    for (int i = 0; i < total; ++i) {
        d[i] = 1000000000;
    }
    q[0] = s;
    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int init_dist_and_push(int *d, int h, int w, int s, int *q)
{
    int total = h * w;

    if (total > 0) {
        int32_t *dp = (int32_t *)d;
        size_t n = (size_t)total;
        size_t vlmax = __riscv_vsetvl_e32m1(n);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
        vint32m1_t vfill = __riscv_vmv_v_x_i32m1((int32_t)1000000000, vlmax);

        for (size_t i = 0; i < n; i += vlmax) {
            size_t rem = n - i;
            vbool32_t active = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)rem, vlmax);
            __riscv_vse32_v_i32m1_m(active, dp + i, vfill, vlmax);
        }
    }

    q[0] = s;
    return 1;
}
