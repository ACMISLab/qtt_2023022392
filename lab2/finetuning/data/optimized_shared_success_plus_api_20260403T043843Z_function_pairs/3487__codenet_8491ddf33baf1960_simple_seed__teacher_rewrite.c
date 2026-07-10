/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3487
 * Dataset record id: teacher::codenet_8491ddf33baf1960_simple_seed::grounded_direct_v1
 * sample_id: codenet_8491ddf33baf1960_simple_seed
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
void scale_by_ten(const int *input, int *output, int n)
{
    for (int i = 0; i < n; ++i) {
        output[i] = input[i] * 10;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void scale_by_ten(const int *input, int *output, int n)
{
    if (n <= 0) return;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(input + i), vl);
        v = __riscv_vmul_vx_i32m1(v, (int32_t)10, vl);
        __riscv_vse32_v_i32m1((int32_t *)(output + i), v, vl);
        i += (int)vl;
    }
}
