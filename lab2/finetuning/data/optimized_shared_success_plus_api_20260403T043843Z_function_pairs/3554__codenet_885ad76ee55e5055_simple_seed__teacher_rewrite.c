/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3554
 * Dataset record id: teacher::codenet_885ad76ee55e5055_simple_seed::grounded_direct_v1
 * sample_id: codenet_885ad76ee55e5055_simple_seed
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
int solve(int a, int b, int *roadnet) {
    int total = a * b;
    for (int i = 0; i < total; ++i) {
        roadnet[i] = 0;
    }
    if (total > 0) {
        roadnet[0] = 1;
    }
    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve(int a, int b, int *roadnet)
{
    int total = a * b;

    if (total > 0) {
        int32_t *dst = (int32_t *)roadnet;
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)total);
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vlmax);

        int i = 0;
        while (i < total) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
            __riscv_vse32_v_i32m1(dst + i, vz, vl);
            i += (int)vl;
        }
        roadnet[0] = 1;
    }

    return 0;
}
