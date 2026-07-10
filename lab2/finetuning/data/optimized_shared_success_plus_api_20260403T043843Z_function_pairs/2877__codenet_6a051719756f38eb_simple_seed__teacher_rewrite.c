/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2877
 * Dataset record id: teacher::codenet_6a051719756f38eb_simple_seed::grounded_direct_v1
 * sample_id: codenet_6a051719756f38eb_simple_seed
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
void update_dp2_from_p(const int *p, int *dp2, int size) {
    dp2[0] = 0;
    for (int i = 1; i <= size; ++i) {
        int v = p[i];
        dp2[i] = (v % 2 != 0) ? 1 : 0;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void update_dp2_from_p(const int *p, int *dp2, int size)
{
    dp2[0] = 0;
    if (size <= 0) {
        return;
    }

    int i = 1;
    while (i <= size) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(size - i + 1));
        vint32m1_t vp = __riscv_vle32_v_i32m1((const int32_t *)(p + i), vl);
        vint32m1_t vout = __riscv_vand_vx_i32m1(vp, 1, vl);
        __riscv_vse32_v_i32m1((int32_t *)(dp2 + i), vout, vl);
        i += (int)vl;
    }
}
