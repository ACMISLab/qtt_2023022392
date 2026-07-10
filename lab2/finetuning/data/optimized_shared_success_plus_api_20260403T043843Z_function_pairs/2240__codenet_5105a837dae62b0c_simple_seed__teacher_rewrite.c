/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2240
 * Dataset record id: teacher::codenet_5105a837dae62b0c_simple_seed::grounded_direct_v1
 * sample_id: codenet_5105a837dae62b0c_simple_seed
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
_Bool calc(const int *restrict n, const int *restrict m, int npos, int mpos, int nite, int mite) {
    int TaroSum = 0;
    int HanakoSum = 0;

    for (int i = 0; i < nite; ++i) {
        TaroSum += (i != npos) ? n[i] : m[mpos];
    }

    for (int i = 0; i < mite; ++i) {
        HanakoSum += (i != mpos) ? m[i] : n[npos];
    }

    return TaroSum > HanakoSum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
_Bool calc(const int *restrict n, const int *restrict m, int npos, int mpos, int nite, int mite)
{
    int sum_n = 0;
    int sum_m = 0;

    if (nite > 0) {
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)nite);
        int i = 0;
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
        for (; i + (int)vlmax <= nite; i += (int)vlmax) {
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(n + i), vlmax);
            vacc = __riscv_vadd_vv_i32m1(vacc, v, vlmax);
        }
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        size_t vl1 = __riscv_vsetvl_e32m1((size_t)1);
        int32_t tmp = 0;
        __riscv_vse32_v_i32m1(&tmp, vred, vl1);
        sum_n = (int)tmp;
        for (; i < nite; ++i) {
            sum_n += n[i];
        }
    }

    if (mite > 0) {
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)mite);
        int i = 0;
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
        for (; i + (int)vlmax <= mite; i += (int)vlmax) {
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(m + i), vlmax);
            vacc = __riscv_vadd_vv_i32m1(vacc, v, vlmax);
        }
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        size_t vl1 = __riscv_vsetvl_e32m1((size_t)1);
        int32_t tmp = 0;
        __riscv_vse32_v_i32m1(&tmp, vred, vl1);
        sum_m = (int)tmp;
        for (; i < mite; ++i) {
            sum_m += m[i];
        }
    }

    int TaroSum = sum_n;
    int HanakoSum = sum_m;

    if (npos >= 0 && npos < nite) {
        TaroSum += m[mpos] - n[npos];
    }

    if (mpos >= 0 && mpos < mite) {
        HanakoSum += n[npos] - m[mpos];
    }

    return TaroSum > HanakoSum;
}
