/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5822
 * Dataset record id: teacher::codenet_f3c68024322ca3c7_simple_seed::grounded_direct_v1
 * sample_id: codenet_f3c68024322ca3c7_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
 * profile_bucket: vec1d_int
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
int init_distance_and_queue(int *d, int n, int inf, int *queue, int start) {
    for (int i = 0; i < n; ++i) {
        d[i] = inf;
    }
    queue[0] = start;
    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int init_distance_and_queue(int *d, int n, int inf, int *queue, int start)
{
    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(n - i));
        vint32m8_t v = __riscv_vmv_v_x_i32m8((int32_t)inf, vl);
        __riscv_vse32_v_i32m8((int32_t *)d + i, v, vl);
        i += (int)vl;
    }
    queue[0] = start;
    return 1;
}
