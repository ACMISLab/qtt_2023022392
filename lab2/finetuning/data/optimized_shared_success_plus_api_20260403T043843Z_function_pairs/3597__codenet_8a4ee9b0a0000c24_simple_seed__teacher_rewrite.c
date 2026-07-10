/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3597
 * Dataset record id: teacher::codenet_8a4ee9b0a0000c24_simple_seed::grounded_direct_v1
 * sample_id: codenet_8a4ee9b0a0000c24_simple_seed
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
void convert_last_digit_to_char(const int *x, char *str, int l) {
    for (int i = 0; i < l; ++i) {
        str[i] = (char)((x[i] % 10) + '0');
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void convert_last_digit_to_char(const int *x, char *str, int l)
{
    for (int i = 0; i < l; ) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(l - i));
        vint32m4_t vx = __riscv_vle32_v_i32m4((const int32_t *)(x + i), vl);
        vint32m4_t vr = __riscv_vrem_vx_i32m4(vx, 10, vl);
        vr = __riscv_vadd_vx_i32m4(vr, (int32_t)'0', vl);

        vint16m2_t v16 = __riscv_vnsra_wx_i16m2(vr, 0, vl);
        vint8m1_t v8 = __riscv_vnsra_wx_i8m1(v16, 0, vl);
        __riscv_vse8_v_i8m1((int8_t *)(str + i), v8, vl);

        i += (int)vl;
    }
}
