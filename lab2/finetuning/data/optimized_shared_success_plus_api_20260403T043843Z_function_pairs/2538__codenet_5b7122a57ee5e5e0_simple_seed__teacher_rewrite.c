/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2538
 * Dataset record id: teacher::codenet_5b7122a57ee5e5e0_simple_seed::grounded_direct_v1
 * sample_id: codenet_5b7122a57ee5e5e0_simple_seed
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
void init_distance_seed(int *d, int h, int w, int maxn, int start_idx) {
    int i;
    int total = h * w;
    for (i = 0; i < total; ++i) {
        d[i] = maxn;
    }
    d[start_idx] = 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init_distance_seed(int *d, int h, int w, int maxn, int start_idx)
{
    int total = h * w;

    if (total > 0) {
        size_t n = (size_t)total;
        size_t idx = 0;
        while (idx < n) {
            size_t vl = __riscv_vsetvl_e32m4(n - idx);
            vint32m4_t v = __riscv_vmv_v_x_i32m4(maxn, vl);
            __riscv_vse32_v_i32m4(d + idx, v, vl);
            idx += vl;
        }
    }

    d[start_idx] = 0;
}
