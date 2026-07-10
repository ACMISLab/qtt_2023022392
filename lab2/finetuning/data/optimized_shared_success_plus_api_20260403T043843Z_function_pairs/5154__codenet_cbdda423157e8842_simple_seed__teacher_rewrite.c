/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5154
 * Dataset record id: teacher::codenet_cbdda423157e8842_simple_seed::grounded_direct_v1
 * sample_id: codenet_cbdda423157e8842_simple_seed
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
void fill_digits_and_pad_zeros(const char *x, int x_len, int L, int *v) {
    for (int i = 0; i < L; ++i) {
        v[i] = (i < x_len) ? (x[i] - '0') : 0;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void fill_digits_and_pad_zeros(const char *x, int x_len, int L, int *v)
{
    if (L <= 0) return;

    int digits_end = x_len;
    if (digits_end > L) digits_end = L;
    if (digits_end < 0) digits_end = 0;

    int i = 0;
    while (i < digits_end) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(digits_end - i));

        vint8m1_t vch = __riscv_vle8_v_i8m1((const int8_t *)(x + i), vl);
        vch = __riscv_vsub_vx_i8m1(vch, (int8_t)'0', vl);

        vint16m2_t v16 = __riscv_vwadd_vx_i16m2(vch, (int8_t)0, vl);
        vint32m4_t v32 = __riscv_vwadd_vx_i32m4(v16, (int16_t)0, vl);
        __riscv_vse32_v_i32m4((int32_t *)(v + i), v32, vl);

        i += (int)vl;
    }

    while (i < L) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(L - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(v + i), vz, vl);
        i += (int)vl;
    }
}
