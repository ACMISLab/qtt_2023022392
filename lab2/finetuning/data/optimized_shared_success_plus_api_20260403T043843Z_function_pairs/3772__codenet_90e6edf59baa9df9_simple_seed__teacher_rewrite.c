/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3772
 * Dataset record id: teacher::codenet_90e6edf59baa9df9_simple_seed::grounded_direct_v1
 * sample_id: codenet_90e6edf59baa9df9_simple_seed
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
int YtoD(int Year, const int *month_days) {
    int total = 0;
    for (int i = 0; i < 10; ++i) {
        total += month_days[i];
    }
    total += ((Year % 4 == 0 && Year % 100 != 0) || (Year % 400 == 0));
    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int YtoD(int Year, const int *month_days)
{
    size_t vl = __riscv_vsetvl_e32m8(10);
    vint32m8_t vsum = __riscv_vmv_v_x_i32m8(0, vl);
    for (int i = 0; i < 10; i += (int)vl) {
        vint32m8_t v =
            __riscv_vle32_v_i32m8((const int32_t *)(month_days + i), vl);
        vsum = __riscv_vadd_vv_i32m8(vsum, v, vl);
    }
    vint32m1_t acc0 = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t red = __riscv_vredsum_vs_i32m8_i32m1(vsum, acc0, vl);
    int total = (int)__riscv_vmv_x_s_i32m1_i32(red);

    total += ((Year % 4 == 0 && Year % 100 != 0) || (Year % 400 == 0));
    return total;
}
