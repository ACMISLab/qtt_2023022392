/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2196
 * Dataset record id: teacher::codenet_4fe25605d9acc8f6_simple_seed::grounded_direct_v1
 * sample_id: codenet_4fe25605d9acc8f6_simple_seed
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
int grid_distance_simple(const char *mp, int *d, int n, int goal_idx) {
    int i = 0;
    while (i < n) {
        if (mp[i] == 'X') {
            d[i] = -1;
        }
        ++i;
    }
    if (goal_idx < 0 || goal_idx >= n) {
        return -1;
    }
    return d[goal_idx];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int grid_distance_simple(const char *mp, int *d, int n, int goal_idx)
{
    size_t n_u = (n > 0) ? (size_t)n : 0;
    for (size_t i = 0; i < n_u;) {
        size_t vl = __riscv_vsetvl_e8m1(n_u - i);
        vuint8m1_t vmp = __riscv_vle8_v_u8m1((const uint8_t *)(mp + i), vl);
        vbool8_t mx = __riscv_vmseq_vx_u8m1_b8(vmp, (uint8_t)'X', vl);

        vint32m4_t vneg1 = __riscv_vmv_v_x_i32m4(-1, vl);
        __riscv_vse32_v_i32m4_m(mx, (int32_t *)(d + i), vneg1, vl);
        i += vl;
    }

    if (goal_idx < 0 || goal_idx >= n) {
        return -1;
    }
    return d[goal_idx];
}
