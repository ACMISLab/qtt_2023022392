/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5354
 * Dataset record id: teacher::codenet_d5199e8c24b71a6d_simple_seed::grounded_direct_v1
 * sample_id: codenet_d5199e8c24b71a6d_simple_seed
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
int sort_digits_desc(const int *digits, int y) {
    int ans = 0;
    for (int d = 9; d >= 0; --d) {
        for (int j = 0; j < y; ++j) {
            if (digits[j] == d) {
                ans = ans * 10 + d;
            }
        }
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sort_digits_desc(const int *digits, int y)
{
    int ans = 0;
    if (y <= 0) return 0;

    const int32_t *p = (const int32_t *)digits;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)y);

    for (int d = 9; d >= 0; --d) {
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        for (int i = 0; i < y; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(y - i));

            vint32m1_t v = __riscv_vle32_v_i32m1(p + i, vl);
            vbool32_t m = __riscv_vmseq_vx_i32m1_b32(v, (int32_t)d, vl);

            vint32m1_t zeros = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t ones = __riscv_vmerge_vxm_i32m1(zeros, 1, m, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, ones, vl);

            i += (int)vl;
        }

        vint32m1_t acc0 = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, acc0, vlmax);
        int32_t tmp;
        __riscv_vse32_v_i32m1(&tmp, red, 1);
        int count = (int)tmp;

        for (int k = 0; k < count; ++k) {
            ans = ans * 10 + d;
        }
    }

    return ans;
}
