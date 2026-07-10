/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3945
 * Dataset record id: teacher::codenet_96c6c2fbc588f451_simple_seed::grounded_direct_v1
 * sample_id: codenet_96c6c2fbc588f451_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: mat2d_int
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
void init(int (*restrict t)[30]) {
    int *restrict p = &t[0][0];
    for (int i = 0; i < 900; ++i) {
        p[i] = 0;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init(int (*restrict t)[30])
{
    int32_t *restrict p = (int32_t *)&t[0][0];
    size_t remaining = 900;

    while (remaining) {
        size_t vl = __riscv_vsetvl_e32m8(remaining);
        vint32m8_t vz = __riscv_vmv_v_x_i32m8(0, vl);
        __riscv_vse32_v_i32m8(p, vz, vl);
        p += vl;
        remaining -= vl;
    }
}
