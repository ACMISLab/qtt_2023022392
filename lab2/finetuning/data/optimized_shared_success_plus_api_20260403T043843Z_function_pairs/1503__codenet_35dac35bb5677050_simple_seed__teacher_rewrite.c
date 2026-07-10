/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1503
 * Dataset record id: teacher::codenet_35dac35bb5677050_simple_seed::grounded_direct_v1
 * sample_id: codenet_35dac35bb5677050_simple_seed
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
void add_decimal4(int v1[4], const int v2[4]) {
    for (int i = 0; i < 4; ++i) {
        v1[i] += v2[i];
    }
    for (int i = 3; i > 0; --i) {
        if (v1[i] >= 10) {
            v1[i] -= 10;
            v1[i - 1] += 1;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void add_decimal4(int v1[4], const int v2[4])
{
    size_t vl = __riscv_vsetvl_e32m1(4);
    vint32m1_t a = __riscv_vle32_v_i32m1((const int32_t *)v1, vl);
    vint32m1_t b = __riscv_vle32_v_i32m1((const int32_t *)v2, vl);
    a = __riscv_vadd_vv_i32m1(a, b, vl);
    __riscv_vse32_v_i32m1((int32_t *)v1, a, vl);

    for (int j = 3; j > 0; --j) {
        if (v1[j] >= 10) {
            v1[j] -= 10;
            v1[j - 1] += 1;
        }
    }
}
