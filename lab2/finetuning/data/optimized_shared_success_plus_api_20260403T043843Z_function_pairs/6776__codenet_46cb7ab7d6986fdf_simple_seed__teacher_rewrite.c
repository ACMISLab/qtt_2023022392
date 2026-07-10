/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6776
 * Dataset record id: teacher::codenet_46cb7ab7d6986fdf_simple_seed::grounded_direct_v1
 * sample_id: codenet_46cb7ab7d6986fdf_simple_seed
 * split: val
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
void mix_with_global_bias(const int *ta, const int *ha, int *out, int n, int m) {
    int sumTa = 0;
    int sumHa = 0;
    int limit = n > m ? n : m;
    for (int i = 0; i < limit; ++i) {
        if (i < n) sumTa += ta[i];
        if (i < m) sumHa += ha[i];
    }
    int bias = sumTa - sumHa;
    int len = n < m ? n : m;
    for (int i = 0; i < len; ++i) {
        out[i] = ta[i] - ha[i] + bias;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mix_with_global_bias(const int *ta, const int *ha, int *out, int n, int m)
{
    int sumTa = 0;
    int sumHa = 0;

    if (n > 0) {
        const int32_t *pta = (const int32_t *)ta;
        size_t vlmax32 = __riscv_vsetvl_e32m1((size_t)-1);
        size_t vlmax64 = __riscv_vsetvl_e64m2(vlmax32);
        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax64);
        size_t max_used = 0;

        for (int i = 0; i < n; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            vint32m1_t v = __riscv_vle32_v_i32m1(pta + i, vl);
            vint64m2_t v64 = __riscv_vwadd_vx_i64m2(v, 0, vl);
            vacc = __riscv_vadd_vv_i64m2(vacc, v64, vl);
            if (vl > max_used)
                max_used = vl;
            i += (int)vl;
        }

        size_t vl_red = __riscv_vsetvl_e64m2(max_used);
        vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vl_red);
        vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vl_red);
        long long tmp = 0;
        size_t one = __riscv_vsetvl_e64m1(1);
        __riscv_vse64_v_i64m1((int64_t *)&tmp, vred, one);
        sumTa = (int)tmp;
    }

    if (m > 0) {
        const int32_t *pha = (const int32_t *)ha;
        size_t vlmax32 = __riscv_vsetvl_e32m1((size_t)-1);
        size_t vlmax64 = __riscv_vsetvl_e64m2(vlmax32);
        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax64);
        size_t max_used = 0;

        for (int i = 0; i < m; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(m - i));
            vint32m1_t v = __riscv_vle32_v_i32m1(pha + i, vl);
            vint64m2_t v64 = __riscv_vwadd_vx_i64m2(v, 0, vl);
            vacc = __riscv_vadd_vv_i64m2(vacc, v64, vl);
            if (vl > max_used)
                max_used = vl;
            i += (int)vl;
        }

        size_t vl_red = __riscv_vsetvl_e64m2(max_used);
        vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vl_red);
        vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vl_red);
        long long tmp = 0;
        size_t one = __riscv_vsetvl_e64m1(1);
        __riscv_vse64_v_i64m1((int64_t *)&tmp, vred, one);
        sumHa = (int)tmp;
    }

    int bias = sumTa - sumHa;
    int len = n < m ? n : m;
    if (len <= 0) return;

    const int32_t *pta2 = (const int32_t *)ta;
    const int32_t *pha2 = (const int32_t *)ha;
    int32_t *pout = (int32_t *)out;

    for (int i = 0; i < len; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(len - i));
        vint32m1_t vta = __riscv_vle32_v_i32m1(pta2 + i, vl);
        vint32m1_t vha = __riscv_vle32_v_i32m1(pha2 + i, vl);
        vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vta, vha, vl);
        vint32m1_t vout = __riscv_vadd_vx_i32m1(vdiff, (int32_t)bias, vl);
        __riscv_vse32_v_i32m1(pout + i, vout, vl);
        i += (int)vl;
    }
}
