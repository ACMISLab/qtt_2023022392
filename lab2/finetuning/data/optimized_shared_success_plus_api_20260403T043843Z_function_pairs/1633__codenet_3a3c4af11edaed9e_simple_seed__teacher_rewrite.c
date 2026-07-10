/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1633
 * Dataset record id: teacher::codenet_3a3c4af11edaed9e_simple_seed::grounded_direct_v1
 * sample_id: codenet_3a3c4af11edaed9e_simple_seed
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
int update(int ai, int *vals, int l) {
    int max = 0;
    for (int i = 0; i < l; ++i) {
        int digit = ai % 10;
        vals[i] = digit;
        if (digit > max) {
            max = digit;
        }
        ai /= 10;
    }
    return max;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int update(int ai, int *vals, int l)
{
    if (l <= 0) {
        return 0;
    }

    int k = (l < 10) ? l : 10;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)k);
    vint32m1_t vmaxv = __riscv_vmv_v_x_i32m1(0, vlmax);

    int32_t pow10[10];
    if (k > 0) {
        pow10[0] = 1;
        for (int i = 1; i < k; ++i) {
            pow10[i] = pow10[i - 1] * 10;
        }

        for (int i = 0; i < k; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(k - i));
            vint32m1_t vden = __riscv_vle32_v_i32m1(pow10 + i, vl);
            vint32m1_t vai = __riscv_vmv_v_x_i32m1(ai, vl);
            vint32m1_t vq = __riscv_vdiv_vv_i32m1(vai, vden, vl);
            vint32m1_t vd = __riscv_vrem_vx_i32m1(vq, 10, vl);
            __riscv_vse32_v_i32m1((int32_t *)(vals + i), vd, vl);

            vint32m1_t vdn = __riscv_vmax_vx_i32m1(vd, 0, vl);
            vmaxv = __riscv_vmax_vv_i32m1(vmaxv, vdn, vl);
            i += (int)vl;
        }
    }

    for (int i = k; i < l; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(l - i));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(vals + i), vzero, vl);
        i += (int)vl;
    }

    vint32m1_t vinit = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vres = __riscv_vredmax_vs_i32m1_i32m1(vmaxv, vinit, vlmax);
    return (int)__riscv_vmv_x_s_i32m1_i32(vres);
}
