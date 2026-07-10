/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2871
 * Dataset record id: teacher::codenet_69aee1b63f26dbef_simple_seed::grounded_direct_v1
 * sample_id: codenet_69aee1b63f26dbef_simple_seed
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
int simple_seed(const int *restrict number, int l) {
    int max_num = 0;
    int min_num = 0;
    for (int i = 0; i < l; ++i) {
        max_num = max_num * 10 + number[i];
        min_num = min_num * 10 + number[l - 1 - i];
    }
    return max_num - min_num;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(const int *restrict number, int l)
{
    if (l <= 0) {
        return 0;
    }

    int32_t pow10[l];
    pow10[0] = 1;
    for (int i = 1; i < l; ++i) {
        pow10[i] = pow10[i - 1] * 10;
    }

    const int32_t *num = (const int32_t *)number;

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    for (int i = 0; i < l;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(l - i));

        vint32m1_t vdig = __riscv_vle32_v_i32m1(num + i, vl);
        vint32m1_t vpow_fwd = __riscv_vle32_v_i32m1(pow10 + i, vl);

        const int32_t *pow_rev_base = pow10 + (l - 1 - i);
        ptrdiff_t pow_rev_stride = -(ptrdiff_t)sizeof(int32_t);
        vint32m1_t vpow_rev = __riscv_vlse32_v_i32m1(pow_rev_base, pow_rev_stride, vl);

        vint32m1_t vweight = __riscv_vsub_vv_i32m1(vpow_rev, vpow_fwd, vl);
        vacc = __riscv_vwmacc_vv_i64m2(vacc, vdig, vweight, vl);

        i += (int)vl;
    }

    size_t vlr = __riscv_vsetvl_e64m2(vlmax);
    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vlr);
    vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlr);
    int64_t sum = __riscv_vmv_x_s_i64m1_i64(vsum);
    return (int)sum;
}
