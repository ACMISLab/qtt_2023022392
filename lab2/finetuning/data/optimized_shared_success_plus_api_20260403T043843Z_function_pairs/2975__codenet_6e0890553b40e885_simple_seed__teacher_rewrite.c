/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2975
 * Dataset record id: teacher::codenet_6e0890553b40e885_simple_seed::grounded_direct_v1
 * sample_id: codenet_6e0890553b40e885_simple_seed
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
void memoinitial(int *memo) {
    for (int j = 0; j < 21; j++) {
        memo[j] = 0;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void memoinitial(int *memo)
{
    int32_t *base = (int32_t *)memo;
    const size_t len = 21;
    for (size_t i = 0; i < len; ) {
        size_t vl = __riscv_vsetvl_e32m1(len - i);
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(base + i, vz, vl);
        i += vl;
    }
}
