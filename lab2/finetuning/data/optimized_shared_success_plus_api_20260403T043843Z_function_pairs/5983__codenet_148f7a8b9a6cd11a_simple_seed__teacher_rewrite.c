/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5983
 * Dataset record id: teacher::codenet_148f7a8b9a6cd11a_simple_seed::whitelist_strict_v1
 * sample_id: codenet_148f7a8b9a6cd11a_simple_seed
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
int digit_max_min_diff(const int *digits, int m) {
    int max = 0;
    int min = 0;
    for (int i = 0; i < m; ++i) {
        max = max * 10 + digits[i];
        min = min * 10 + digits[m - 1 - i];
    }
    return max - min;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int digit_max_min_diff(const int *digits, int m)
{
    if (m <= 0) {
        return 0;
    }

    const int32_t *d = (const int32_t *)digits;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)m);

    vint32m1_t acc_max = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t acc_min = __riscv_vmv_v_x_i32m1(0, vlmax);

    int32_t pow_base = 1;
    int32_t powbuf[vlmax];

    int idx = 0;
    int limit = m - (int)vlmax;
    while (idx <= limit) {
        for (size_t k = 0; k < vlmax; ++k) {
            powbuf[k] = pow_base;
            pow_base *= 10;
        }

        vint32m1_t vpow = __riscv_vle32_v_i32m1((const int32_t *)powbuf, vlmax);
        vint32m1_t vdig_min = __riscv_vle32_v_i32m1(d + idx, vlmax);
        vint32m1_t vdig_max = __riscv_vlse32_v_i32m1(d + (m - 1 - idx), -4, vlmax);

        acc_min = __riscv_vmacc_vv_i32m1(acc_min, vdig_min, vpow, vlmax);
        acc_max = __riscv_vmacc_vv_i32m1(acc_max, vdig_max, vpow, vlmax);

        idx += (int)vlmax;
    }

    int rem = m - idx;
    if (rem > 0) {
        int32_t digbuf_min[vlmax];
        int32_t digbuf_max[vlmax];

        for (size_t k = 0; k < vlmax; ++k) {
            powbuf[k] = 0;
            digbuf_min[k] = 0;
            digbuf_max[k] = 0;
        }

        for (int k = 0; k < rem; ++k) {
            powbuf[k] = pow_base;
            pow_base *= 10;
            digbuf_min[k] = d[idx + k];
            digbuf_max[k] = d[m - 1 - (idx + k)];
        }

        vint32m1_t vpow = __riscv_vle32_v_i32m1((const int32_t *)powbuf, vlmax);
        vint32m1_t vdig_min = __riscv_vle32_v_i32m1((const int32_t *)digbuf_min, vlmax);
        vint32m1_t vdig_max = __riscv_vle32_v_i32m1((const int32_t *)digbuf_max, vlmax);

        acc_min = __riscv_vmacc_vv_i32m1(acc_min, vdig_min, vpow, vlmax);
        acc_max = __riscv_vmacc_vv_i32m1(acc_max, vdig_max, vpow, vlmax);
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    int max = __riscv_vmv_x_s_i32m1_i32(
        __riscv_vredsum_vs_i32m1_i32m1(acc_max, vzero, vlmax));
    int min = __riscv_vmv_x_s_i32m1_i32(
        __riscv_vredsum_vs_i32m1_i32m1(acc_min, vzero, vlmax));
    return max - min;
}
