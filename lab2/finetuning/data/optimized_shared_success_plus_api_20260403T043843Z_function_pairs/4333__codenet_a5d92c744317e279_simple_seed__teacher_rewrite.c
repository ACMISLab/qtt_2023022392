/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4333
 * Dataset record id: teacher::codenet_a5d92c744317e279_simple_seed::grounded_direct_v1
 * sample_id: codenet_a5d92c744317e279_simple_seed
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
void seed_digits_pad(int a, int b, int *v) {
    for (int i = 0; i < b; ++i) {
        int has_digit = a > 0;
        v[i] = has_digit ? (a % 10) : 0;
        a = has_digit ? (a / 10) : 0;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
#include <riscv_vector.h>
#include <stddef.h>
#include <stdint.h>

void seed_digits_pad(int a, int b, int *v)
{
    if (b <= 0) {
        return;
    }

    int32_t *out = (int32_t *)v;

    int i = 0;
    if (a > 0) {
        int cur = a;
        for (; i < b && cur > 0; ++i) {
            out[i] = (int32_t)(cur % 10);
            cur /= 10;
        }
    }

    for (int idx = i; idx < b;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(b - idx));
        __riscv_vse32_v_i32m1(out + idx, __riscv_vmv_v_x_i32m1(0, vl), vl);
        idx += (int)vl;
    }
}
