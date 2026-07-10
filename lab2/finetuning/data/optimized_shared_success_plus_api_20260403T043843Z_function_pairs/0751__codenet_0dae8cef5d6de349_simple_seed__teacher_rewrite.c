/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0751
 * Dataset record id: teacher::codenet_0dae8cef5d6de349_simple_seed::grounded_direct_v1
 * sample_id: codenet_0dae8cef5d6de349_simple_seed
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
void append_kaprekar_diff(const int *b, int l, int *a, int *j) {
    int n1 = 0;
    int n2 = 0;
    for (int i = 1; i <= l; ++i) {
        n1 = n1 * 10 + b[i];
        n2 = n2 * 10 + b[l + 1 - i];
    }
    *j = *j + 1;
    a[*j] = n2 - n1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void append_kaprekar_diff(const int *b, int l, int *a, int *j)
{
    int diff = 0;

    if (l > 0) {
        int32_t pow_r = 1;
        for (int i = 1; i < l; ++i) {
            pow_r *= 10;
        }

        size_t n = (size_t)l;
        size_t vlmax = __riscv_vsetvlmax_e32m1();
        int32_t wbuf[vlmax];

        int32_t pow_l = 1;
        size_t pos = 0;
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        for (; pos + vlmax <= n; pos += vlmax) {
            for (size_t k = 0; k < vlmax; ++k) {
                wbuf[k] = pow_l - pow_r;
                pow_l *= 10;
                pow_r /= 10;
            }

            const int32_t *bp = (const int32_t *)(b + 1 + (int)pos);
            vint32m1_t vb = __riscv_vle32_v_i32m1(bp, vlmax);
            vint32m1_t vw = __riscv_vle32_v_i32m1(wbuf, vlmax);
            vint32m1_t vprod = __riscv_vmul_vv_i32m1(vb, vw, vlmax);
            vacc = __riscv_vadd_vv_i32m1(vacc, vprod, vlmax);
        }

        int tail_sum = 0;
        if (pos < n) {
            size_t vl = __riscv_vsetvl_e32m1(n - pos);
            for (size_t k = 0; k < vl; ++k) {
                wbuf[k] = pow_l - pow_r;
                pow_l *= 10;
                pow_r /= 10;
            }

            const int32_t *bp = (const int32_t *)(b + 1 + (int)pos);
            vint32m1_t vb = __riscv_vle32_v_i32m1(bp, vl);
            vint32m1_t vw = __riscv_vle32_v_i32m1(wbuf, vl);
            vint32m1_t vprod = __riscv_vmul_vv_i32m1(vb, vw, vl);
            vint32m1_t acc0 = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vprod, acc0, vl);
            int32_t tmp;
            __riscv_vse32_v_i32m1(&tmp, vred, 1);
            tail_sum = (int)tmp;
        }

        {
            vint32m1_t acc0 = __riscv_vmv_v_x_i32m1(0, vlmax);
            vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, acc0, vlmax);
            int32_t tmp;
            __riscv_vse32_v_i32m1(&tmp, vred, 1);
            diff = (int)tmp + tail_sum;
        }
    }

    int jj = *j + 1;
    *j = jj;
    a[jj] = diff;
}
