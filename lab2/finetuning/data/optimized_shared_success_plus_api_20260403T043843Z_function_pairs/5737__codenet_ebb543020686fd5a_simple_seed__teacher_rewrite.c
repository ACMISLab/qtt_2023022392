/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5737
 * Dataset record id: teacher::codenet_ebb543020686fd5a_simple_seed::grounded_direct_v1
 * sample_id: codenet_ebb543020686fd5a_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
void init_distances(int mx, int my, int inf, int *d) {
    for (int i = 0; i < mx; ++i) {
        for (int j = 0; j < my; ++j) {
            d[i * my + j] = inf;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init_distances(int mx, int my, int inf, int *d)
{
    int n = mx * my;
    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(n - i));
        vint32m8_t vfill = __riscv_vmv_v_x_i32m8((int32_t)inf, vl);
        __riscv_vse32_v_i32m8((int32_t *)(d + i), vfill, vl);
        i += (int)vl;
    }
}
