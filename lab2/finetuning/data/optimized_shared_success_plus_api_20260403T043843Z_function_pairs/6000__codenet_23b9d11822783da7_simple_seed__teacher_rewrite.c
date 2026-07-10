/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6000
 * Dataset record id: teacher::codenet_23b9d11822783da7_simple_seed::whitelist_strict_v1
 * sample_id: codenet_23b9d11822783da7_simple_seed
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
int simple_seed(int *restrict num, int m) {
    if (m <= 0) {
        return 0;
    }

    int ret = 0;
    int factor = 1;
    int i;

    for (i = 0; i < m - 1; ++i) {
        for (int j = m - 1; j > i; --j) {
            int a = num[j];
            int b = num[j - 1];
            int gt = a > b;
            num[j] = gt ? b : a;
            num[j - 1] = gt ? a : b;
        }
        ret += num[i] * factor;
        factor *= 10;
    }

    ret += num[i] * factor;
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(int *restrict num, int m)
{
    if (m <= 0) {
        return 0;
    }
    if (m == 1) {
        return num[0];
    }

    for (int i = 0; i < m - 1; ++i) {
        for (int j = m - 1; j > i; --j) {
            int a = num[j];
            int b = num[j - 1];
            if (a > b) {
                num[j] = b;
                num[j - 1] = a;
            }
        }
    }

    int32_t factors[m];
    factors[0] = 1;
    for (int i = 1; i < m; ++i) {
        factors[i] = factors[i - 1] * 10;
    }

    size_t vl = __riscv_vsetvl_e32m1((size_t)m);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);

    int i = 0;
    for (; i + (int)vl <= m; i += (int)vl) {
        vint32m1_t vnum = __riscv_vle32_v_i32m1((const int32_t *)(num + i), vl);
        vint32m1_t vfac = __riscv_vle32_v_i32m1((const int32_t *)(factors + i), vl);
        vint32m1_t vmul = __riscv_vmul_vv_i32m1(vnum, vfac, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vmul, vl);
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
    int32_t sum_buf[1];
    __riscv_vse32_v_i32m1(sum_buf, vred, __riscv_vsetvl_e32m1(1));
    int ret = (int)sum_buf[0];

    for (; i < m; ++i) {
        ret += num[i] * factors[i];
    }
    return ret;
}
