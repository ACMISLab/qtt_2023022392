/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5663
 * Dataset record id: teacher::codenet_e6030bfd6229145f_simple_seed::grounded_direct_v1
 * sample_id: codenet_e6030bfd6229145f_simple_seed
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
void init(int *pow10) {
    pow10[0] = 1;
    for (int i = 1; i <= 3; ++i) {
        pow10[i] = pow10[i - 1] * 10;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init(int *pow10)
{
    const int32_t tmp[4] = { 1, 10, 100, 1000 };
    size_t vl = __riscv_vsetvl_e32m4(4);
    vint32m4_t v = __riscv_vle32_v_i32m4(tmp, vl);
    __riscv_vse32_v_i32m4((int32_t *)pow10, v, vl);
}
