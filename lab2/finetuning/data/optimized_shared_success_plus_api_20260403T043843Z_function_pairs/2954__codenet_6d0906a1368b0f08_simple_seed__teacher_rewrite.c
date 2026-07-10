/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2954
 * Dataset record id: teacher::codenet_6d0906a1368b0f08_simple_seed::grounded_direct_v1
 * sample_id: codenet_6d0906a1368b0f08_simple_seed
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
int build_number_from_digits(int num, int *b, int l) {
    int n1 = 0;
    int po = 1;
    while (num > 0 && po <= l) {
        b[po] = num - num / 10 * 10;
        n1 = n1 * 10 + b[po];
        num /= 10;
        po++;
    }
    return n1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_number_from_digits(int num, int *b, int l)
{
    int32_t digits[10];
    int k = 0;
    int po = 1;

    while (num > 0 && po <= l) {
        int q = num / 10;
        int d = num - q * 10;
        b[po] = d;
        digits[k] = (int32_t)d;
        num = q;
        ++po;
        if (++k == 10) {
            break;
        }
    }

    if (k <= 0) {
        return 0;
    }

    static const int32_t pow10_desc[10] = {1000000000, 100000000, 10000000,
                                          1000000,    100000,    10000,
                                          1000,       100,       10,
                                          1};
    const int32_t *weights = pow10_desc + (10 - k);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)k);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int i = 0;
    int k_vlmax = (int)vlmax;
    for (; i + k_vlmax <= k; i += k_vlmax) {
        vint32m1_t vdig = __riscv_vle32_v_i32m1(digits + i, vlmax);
        vint32m1_t vwt = __riscv_vle32_v_i32m1(weights + i, vlmax);
        vint32m1_t vmul = __riscv_vmul_vv_i32m1(vdig, vwt, vlmax);
        vacc = __riscv_vadd_vv_i32m1(vacc, vmul, vlmax);
    }
    if (i < k) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(k - i));
        vint32m1_t vdig = __riscv_vle32_v_i32m1(digits + i, vl);
        vint32m1_t vwt = __riscv_vle32_v_i32m1(weights + i, vl);
        vint32m1_t vmul = __riscv_vmul_vv_i32m1(vdig, vwt, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vmul, vl);
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);

    int32_t tmp[1];
    size_t vl_one = __riscv_vsetvl_e32m1(1);
    __riscv_vse32_v_i32m1(tmp, vred, vl_one);
    return (int)tmp[0];
}
