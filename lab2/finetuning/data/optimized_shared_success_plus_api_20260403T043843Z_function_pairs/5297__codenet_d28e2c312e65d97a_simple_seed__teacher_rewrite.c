/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5297
 * Dataset record id: teacher::codenet_d28e2c312e65d97a_simple_seed::grounded_direct_v1
 * sample_id: codenet_d28e2c312e65d97a_simple_seed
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
int accumulate_encoded_digits(const char *in, int n) {
    int sum = 0;
    for (int i = 0; i < n; ++i) {
        if (in[i] >= '0' && in[i] <= '9' && i + 1 < n) {
            int r = in[i] - '0';
            int v = (in[i + 1] >= '0' && in[i + 1] <= '9') ? (in[i + 1] - '0') : 0;
            for (int j = 0; j < r; ++j) {
                sum += v;
            }
            ++i;
        }
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_encoded_digits(const char *in, int n)
{
    if (n <= 1) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e32m4((size_t)-1);
    vint32m4_t vsum = __riscv_vmv_v_x_i32m4(0, vlmax);

    int i = 0;
    while (i < n) {
        unsigned char c0 = (unsigned char)in[i];
        if ((unsigned)(c0 - (unsigned char)'0') > 9u) {
            ++i;
            continue;
        }

        int start = i;
        int end = i + 1;
        while (end < n) {
            unsigned char cx = (unsigned char)in[end];
            if ((unsigned)(cx - (unsigned char)'0') > 9u) {
                break;
            }
            ++end;
        }

        int run_len = end - start;
        int pairs = run_len >> 1;

        for (int p = 0; p < pairs;) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)(pairs - p));

            const int8_t *even_ptr = (const int8_t *)(in + start + (p << 1));
            const int8_t *odd_ptr = even_ptr + 1;

            vint8m1_t ve = __riscv_vlse8_v_i8m1(even_ptr, (ptrdiff_t)2, vl);
            vint8m1_t vo = __riscv_vlse8_v_i8m1(odd_ptr, (ptrdiff_t)2, vl);

            ve = __riscv_vsub_vx_i8m1(ve, (int8_t)'0', vl);
            vo = __riscv_vsub_vx_i8m1(vo, (int8_t)'0', vl);

            vint16m2_t ve16 = __riscv_vwadd_vx_i16m2(ve, (int8_t)0, vl);
            vint16m2_t vo16 = __riscv_vwadd_vx_i16m2(vo, (int8_t)0, vl);

            vint32m4_t ve32 = __riscv_vwadd_vx_i32m4(ve16, (int16_t)0, vl);
            vint32m4_t vo32 = __riscv_vwadd_vx_i32m4(vo16, (int16_t)0, vl);

            vint32m4_t vprod = __riscv_vmul_vv_i32m4(ve32, vo32, vl);
            vsum = __riscv_vadd_vv_i32m4(vsum, vprod, vl);

            p += (int)vl;
        }

        i = end;
    }

    vint32m1_t acc0 = __riscv_vmv_v_x_i32m1(0, 1);
    vint32m1_t red = __riscv_vredsum_vs_i32m4_i32m1(vsum, acc0, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(red);
}
