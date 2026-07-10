/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1608
 * Dataset record id: teacher::codenet_396c7ce6600623bf_simple_seed::grounded_direct_v1
 * sample_id: codenet_396c7ce6600623bf_simple_seed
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
int init_distance_and_queue(int h, int w, int *d, const int start[2], int *q) {
    int idx;
    for (idx = 0; idx < h * w; ++idx) {
        d[idx] = -1;
    }
    q[0] = start[0];
    q[1] = start[1];
    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int init_distance_and_queue(int h, int w, int *d, const int start[2], int *q) {
    int n = h * w;
    if (n > 0) {
        int idx = 0;
        while (idx < n) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)(n - idx));
            vint32m8_t vneg1 = __riscv_vmv_v_x_i32m8(-1, vl);
            __riscv_vse32_v_i32m8((int32_t *)(d + idx), vneg1, vl);
            idx += (int)vl;
        }
    }
    q[0] = start[0];
    q[1] = start[1];
    return 1;
}
