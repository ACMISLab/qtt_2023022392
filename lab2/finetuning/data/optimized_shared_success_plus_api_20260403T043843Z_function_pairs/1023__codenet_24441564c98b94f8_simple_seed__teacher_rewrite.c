/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1023
 * Dataset record id: teacher::codenet_24441564c98b94f8_simple_seed::grounded_direct_v1
 * sample_id: codenet_24441564c98b94f8_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: vec1d_fp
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
void update_field_axis(float *field, int axis, int C) {
    for (int i = 0; i < C; i++) {
        field[axis * C + i] = -field[axis * C + i] + 1.0f;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void update_field_axis(float *field, int axis, int C)
{
    int base = axis * C;
    float *p = field + base;

    for (int i = 0; i < C; ) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(C - i));
        vfloat32m8_t vx = __riscv_vle32_v_f32m8(p + i, vl);
        vfloat32m8_t vout = __riscv_vfrsub_vf_f32m8(vx, 1.0f, vl);
        __riscv_vse32_v_f32m8(p + i, vout, vl);
        i += (int)vl;
    }
}
