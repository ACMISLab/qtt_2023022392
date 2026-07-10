/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3677
 * Dataset record id: teacher::codenet_8cdc851b9e67d10e_simple_seed::grounded_direct_v1
 * sample_id: codenet_8cdc851b9e67d10e_simple_seed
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
void reset_before_after(int N, int *before, int *after) {
    for (int i = N - 1; i >= 0; --i) {
        *(before + i) = -1;
        *(after + i) = -1;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void reset_before_after(int N, int *before, int *after)
{
    if (N <= 0) {
        return;
    }

    int32_t *bp = (int32_t *)before;
    int32_t *ap = (int32_t *)after;
    int i = 0;
    while (i < N) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(N - i));
        vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vl);
        __riscv_vse32_v_i32m1(bp + i, vneg1, vl);
        __riscv_vse32_v_i32m1(ap + i, vneg1, vl);
        i += (int)vl;
    }
}
