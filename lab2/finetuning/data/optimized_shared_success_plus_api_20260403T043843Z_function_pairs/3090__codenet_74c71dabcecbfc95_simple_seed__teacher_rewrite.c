/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3090
 * Dataset record id: teacher::codenet_74c71dabcecbfc95_simple_seed::grounded_direct_v1
 * sample_id: codenet_74c71dabcecbfc95_simple_seed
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
void build_number_array(int *restrict number, const char *restrict a, int l, int a_len) {
    int x = l - a_len;
    for (int i = 0; i < l; ++i) {
        int ai = i - x;
        number[i] = (ai < 0) ? 0 : (a[ai] - '0');
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_number_array(int *restrict number, const char *restrict a, int l, int a_len)
{
    int x = l - a_len;

    int i = 0;
    if (x > 0) {
        int n0 = x;
        for (int j = 0; j < n0; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n0 - j));
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)number + j, vzero, vl);
            j += (int)vl;
        }
        i = x;
    }

    int ai0 = (x > 0) ? 0 : -x;
    int n = l - i;
    const int8_t *ap = (const int8_t *)a + ai0;
    int32_t *np = (int32_t *)number + i;

    for (int j = 0; j < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));
        vint8mf4_t vc8 = __riscv_vle8_v_i8mf4(ap + j, vl);
        vint32m1_t vc32 = __riscv_vsext_vf4_i32m1(vc8, vl);
        vint32m1_t vout = __riscv_vadd_vx_i32m1(vc32, -48, vl);
        __riscv_vse32_v_i32m1(np + j, vout, vl);
        j += (int)vl;
    }
}
