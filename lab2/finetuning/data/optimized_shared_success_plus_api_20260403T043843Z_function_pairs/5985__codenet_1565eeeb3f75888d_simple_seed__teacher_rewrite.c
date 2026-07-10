/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5985
 * Dataset record id: teacher::codenet_1565eeeb3f75888d_simple_seed::whitelist_strict_v1
 * sample_id: codenet_1565eeeb3f75888d_simple_seed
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
int stringint(const char *restrict s, int len) {
    int n = 0;
    int pow = 1;
    for (int i = 0; i < len; ++i) {
        n += pow * (s[len - i - 1] - '0');
        pow *= 10;
    }
    return n;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stringint(const char *restrict s, int len)
{
    if (len <= 0) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)len);
    vint32m1_t acc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int32_t pow_base = 1;
    int32_t powbuf[vlmax];
    int32_t digbuf[vlmax];

    int idx = 0;
    int limit = len - (int)vlmax;
    while (idx <= limit) {
        for (size_t k = 0; k < vlmax; ++k) {
            powbuf[k] = pow_base;
            pow_base *= 10;
            digbuf[k] = (int32_t)(s[len - (idx + (int)k) - 1] - '0');
        }

        vint32m1_t vpow = __riscv_vle32_v_i32m1((const int32_t *)powbuf, vlmax);
        vint32m1_t vdig = __riscv_vle32_v_i32m1((const int32_t *)digbuf, vlmax);
        acc = __riscv_vmacc_vv_i32m1(acc, vdig, vpow, vlmax);

        idx += (int)vlmax;
    }

    int rem = len - idx;
    if (rem > 0) {
        for (size_t k = 0; k < vlmax; ++k) {
            powbuf[k] = 0;
            digbuf[k] = 0;
        }

        for (int k = 0; k < rem; ++k) {
            powbuf[k] = pow_base;
            pow_base *= 10;
            digbuf[k] = (int32_t)(s[len - (idx + k) - 1] - '0');
        }

        vint32m1_t vpow = __riscv_vle32_v_i32m1((const int32_t *)powbuf, vlmax);
        vint32m1_t vdig = __riscv_vle32_v_i32m1((const int32_t *)digbuf, vlmax);
        acc = __riscv_vmacc_vv_i32m1(acc, vdig, vpow, vlmax);
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(
        __riscv_vredsum_vs_i32m1_i32m1(acc, vzero, vlmax));
}
