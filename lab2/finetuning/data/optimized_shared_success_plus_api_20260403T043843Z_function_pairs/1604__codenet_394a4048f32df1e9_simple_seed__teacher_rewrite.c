/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1604
 * Dataset record id: teacher::codenet_394a4048f32df1e9_simple_seed::grounded_direct_v1
 * sample_id: codenet_394a4048f32df1e9_simple_seed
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
void update_month_ret_simple(const int *y, int *m, int *ret, int n) {
    for (int i = 0; i < n; ++i) {
        int month = m[i] + 1;
        int add = 0;
        if (month < 11) {
            int cnt = 11 - month;
            int odd = cnt / 2 + ((month & 1) && (cnt & 1));
            int normal = odd * 20 + (cnt - odd) * 19;
            add = (y[i] % 3 == 0) ? (cnt * 20) : normal;
        }
        m[i] = month;
        ret[i] += add;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void update_month_ret_simple(const int *y, int *m, int *ret, int n)
{
    if (n <= 0) return;

    {
        uintptr_t y0 = (uintptr_t)(const void *)y;
        uintptr_t m0 = (uintptr_t)(const void *)m;
        uintptr_t r0 = (uintptr_t)(const void *)ret;
        size_t bytes = (size_t)n * sizeof(int);

        int overlap_ym = (y0 < m0 + bytes) && (m0 < y0 + bytes);
        int overlap_yr = (y0 < r0 + bytes) && (r0 < y0 + bytes);
        int overlap_mr = (m0 < r0 + bytes) && (r0 < m0 + bytes);

        if ((overlap_ym && y != m) || (overlap_yr && y != ret) || (overlap_mr && m != ret)) {
            for (int i = 0; i < n; ++i) {
                int month = m[i] + 1;
                int add = 0;
                if (month < 11) {
                    int cnt = 11 - month;
                    int odd = cnt / 2 + ((month & 1) && (cnt & 1));
                    int normal = odd * 20 + (cnt - odd) * 19;
                    add = (y[i] % 3 == 0) ? (cnt * 20) : normal;
                }
                m[i] = month;
                ret[i] += add;
            }
            return;
        }
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vy = __riscv_vle32_v_i32m1((const int32_t *)(y + i), vl);
        vint32m1_t vm = __riscv_vle32_v_i32m1((const int32_t *)(m + i), vl);
        vint32m1_t vmonth = __riscv_vadd_vx_i32m1(vm, 1, vl);
        __riscv_vse32_v_i32m1((int32_t *)(m + i), vmonth, vl);

        vbool32_t m_lt11 = __riscv_vmslt_vx_i32m1_b32(vmonth, 11, vl);
        vint32m1_t v11 = __riscv_vmv_v_x_i32m1(11, vl);
        vint32m1_t vcnt = __riscv_vsub_vv_i32m1(v11, vmonth, vl);
        vint32m1_t vcnt_div2 = __riscv_vsra_vx_i32m1(vcnt, 1, vl);
        vint32m1_t vmonth_and1 = __riscv_vand_vx_i32m1(vmonth, 1, vl);
        vint32m1_t vcnt_and1 = __riscv_vand_vx_i32m1(vcnt, 1, vl);
        vint32m1_t vboth1 = __riscv_vand_vv_i32m1(vmonth_and1, vcnt_and1, vl);
        vint32m1_t vodd = __riscv_vadd_vv_i32m1(vcnt_div2, vboth1, vl);

        vint32m1_t vcnt19 = __riscv_vmul_vx_i32m1(vcnt, 19, vl);
        vint32m1_t vnormal = __riscv_vadd_vv_i32m1(vcnt19, vodd, vl);
        vint32m1_t vcnt20 = __riscv_vmul_vx_i32m1(vcnt, 20, vl);

        vint32m1_t vmod3 = __riscv_vrem_vx_i32m1(vy, 3, vl);
        vbool32_t m_ydiv = __riscv_vmseq_vx_i32m1_b32(vmod3, 0, vl);
        vint32m1_t vsel = __riscv_vmerge_vvm_i32m1(vnormal, vcnt20, m_ydiv, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vadd = __riscv_vmerge_vvm_i32m1(vzero, vsel, m_lt11, vl);

        vint32m1_t vret = __riscv_vle32_v_i32m1((const int32_t *)(ret + i), vl);
        vint32m1_t vout = __riscv_vadd_vv_i32m1(vret, vadd, vl);
        __riscv_vse32_v_i32m1((int32_t *)(ret + i), vout, vl);

        i += (int)vl;
    }
}
