/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3450
 * Dataset record id: teacher::codenet_82db73c3ef48d19a_simple_seed::grounded_direct_v1
 * sample_id: codenet_82db73c3ef48d19a_simple_seed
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
void getday(const int *y, const int *m, const int *d, int *out, int n) {
    for (int i = 0; i < n; ++i) {
        int yi = y[i];
        int mi = m[i];
        int di = d[i];
        int years = yi - 1;
        int div3_years = years / 3;
        int year_days = years * 195 + div3_years * 5;
        int k = mi - 1;
        int is_div3_year = (yi % 3 == 0);
        int month_days = is_div3_year * (k * 20) + (1 - is_div3_year) * (k * 19 + (k + 1) / 2);
        out[i] = year_days + month_days + (di - 1);
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void getday(const int *y, const int *m, const int *d, int *out, int n)
{
    if (n <= 0) {
        return;
    }

    const int32_t *py = (const int32_t *)y;
    const int32_t *pm = (const int32_t *)m;
    const int32_t *pd = (const int32_t *)d;
    int32_t *pout = (int32_t *)out;

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vy = __riscv_vle32_v_i32m1(py + i, vl);
        vint32m1_t vm = __riscv_vle32_v_i32m1(pm + i, vl);
        vint32m1_t vd = __riscv_vle32_v_i32m1(pd + i, vl);

        vint32m1_t vyears = __riscv_vadd_vx_i32m1(vy, -1, vl);
        vint32m1_t vdiv3_years = __riscv_vdiv_vx_i32m1(vyears, 3, vl);

        vint32m1_t vyear_days = __riscv_vmul_vx_i32m1(vyears, 195, vl);
        vyear_days = __riscv_vmadd_vx_i32m1(vdiv3_years, 5, vyear_days, vl);

        vint32m1_t vk = __riscv_vadd_vx_i32m1(vm, -1, vl);

        vint32m1_t vy_div3 = __riscv_vdiv_vx_i32m1(vy, 3, vl);
        vint32m1_t vrem = __riscv_vsub_vv_i32m1(vy, __riscv_vmul_vx_i32m1(vy_div3, 3, vl), vl);
        vbool32_t mis_div3 = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);

        vint32m1_t vmd_div3 = __riscv_vmul_vx_i32m1(vk, 20, vl);
        vint32m1_t vmd_non = __riscv_vmul_vx_i32m1(vk, 19, vl);
        vmd_non = __riscv_vadd_vv_i32m1(vmd_non, __riscv_vsra_vx_i32m1(__riscv_vadd_vx_i32m1(vk, 1, vl), 1, vl), vl);

        vint32m1_t vmonth_days = __riscv_vmerge_vvm_i32m1(vmd_non, vmd_div3, mis_div3, vl);

        vint32m1_t vout = __riscv_vadd_vv_i32m1(vyear_days, vmonth_days, vl);
        vout = __riscv_vadd_vv_i32m1(vout, __riscv_vadd_vx_i32m1(vd, -1, vl), vl);

        __riscv_vse32_v_i32m1(pout + i, vout, vl);
        i += (int)vl;
    }
}
