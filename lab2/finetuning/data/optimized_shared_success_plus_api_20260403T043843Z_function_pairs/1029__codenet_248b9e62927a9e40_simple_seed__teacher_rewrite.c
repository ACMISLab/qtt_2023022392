/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1029
 * Dataset record id: teacher::codenet_248b9e62927a9e40_simple_seed::grounded_direct_v1
 * sample_id: codenet_248b9e62927a9e40_simple_seed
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
void table(const int *input, int *t, int n) {
    for (int i = 0; i < n; ++i) {
        t[i] = input[i] > 1;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void table(const int *input, int *t, int n)
{
    if (n <= 0) {
        return;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vin = __riscv_vle32_v_i32m1((const int32_t *)(input + i), vl);
        vbool32_t m = __riscv_vmsgt_vx_i32m1_b32(vin, 1, vl);
        vint32m1_t vout = __riscv_vmv_v_x_i32m1(0, vl);
        vout = __riscv_vmerge_vxm_i32m1(vout, 1, m, vl);
        __riscv_vse32_v_i32m1((int32_t *)(t + i), vout, vl);
        i += (int)vl;
    }
}
