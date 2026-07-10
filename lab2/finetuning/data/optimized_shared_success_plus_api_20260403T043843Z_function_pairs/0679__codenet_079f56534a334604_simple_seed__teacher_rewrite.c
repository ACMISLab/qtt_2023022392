/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0679
 * Dataset record id: teacher::codenet_079f56534a334604_simple_seed::grounded_direct_v1
 * sample_id: codenet_079f56534a334604_simple_seed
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
void init_dis_simple(int *dis, int n, int seed_idx, int value) {
    for (int i = 0; i < n; ++i) {
        dis[i] = 2147483647;
    }
    dis[seed_idx] = value;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init_dis_simple(int *dis, int n, int seed_idx, int value)
{
    int32_t *p = (int32_t *)dis;
    size_t remaining = (n > 0) ? (size_t)n : 0;
    while (remaining) {
        size_t vl = __riscv_vsetvl_e32m4(remaining);
        vint32m4_t vmax = __riscv_vmv_v_x_i32m4(2147483647, vl);
        __riscv_vse32_v_i32m4(p, vmax, vl);
        p += vl;
        remaining -= vl;
    }
    dis[seed_idx] = value;
}
