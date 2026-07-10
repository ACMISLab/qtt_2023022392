/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5077
 * Dataset record id: teacher::codenet_c751d446237b5fc5_simple_seed::grounded_direct_v1
 * sample_id: codenet_c751d446237b5fc5_simple_seed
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
int count_birthday_days(const int *ym, int n, int y, int m, int d) {
    int ans = 0;
    for (int i = 0; i < n; ++i) {
        int year = ym[i * 2];
        int month = ym[i * 2 + 1];
        int maxDay = (year % 3 == 0) ? 20 : ((month % 2 == 0) ? 19 : 20);
        int hit = (year == y && month == m);
        int valid = (d >= 1 && d <= maxDay);
        ans += hit * valid * (maxDay - d + 1);
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_birthday_days(const int *ym, int n, int y, int m, int d)
{
    if (n <= 0) return 0;
    if (d < 1 || d > 20) return 0;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    const ptrdiff_t stride = (ptrdiff_t)2 * (ptrdiff_t)sizeof(int);
    const int32_t dy = (int32_t)y;
    const int32_t dm = (int32_t)m;
    const int32_t add = (int32_t)(1 - d);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        const int32_t *base = (const int32_t *)(ym + (i * 2));

        vint32m1_t vyear = __riscv_vlse32_v_i32m1(base, stride, vl);
        vint32m1_t vmonth = __riscv_vlse32_v_i32m1(base + 1, stride, vl);

        vint32m1_t vrem3 = __riscv_vrem_vx_i32m1(vyear, (int32_t)3, vl);
        vbool32_t mdiv3 = __riscv_vmseq_vx_i32m1_b32(vrem3, 0, vl);

        vint32m1_t vand1 = __riscv_vand_vx_i32m1(vmonth, 1, vl);
        vbool32_t meven = __riscv_vmseq_vx_i32m1_b32(vand1, 0, vl);

        vbool32_t mnotdiv3 = __riscv_vmnot_m_b32(mdiv3, vl);
        vbool32_t mdec = __riscv_vmand_mm_b32(mnotdiv3, meven, vl);

        vint32m1_t vmax = __riscv_vmv_v_x_i32m1(20, vl);
        vmax = __riscv_vmerge_vxm_i32m1(vmax, 19, mdec, vl);

        vbool32_t myear = __riscv_vmseq_vx_i32m1_b32(vyear, dy, vl);
        vbool32_t mmonth = __riscv_vmseq_vx_i32m1_b32(vmonth, dm, vl);
        vbool32_t mhit = __riscv_vmand_mm_b32(myear, mmonth, vl);

        vbool32_t mvalid = __riscv_vmsge_vx_i32m1_b32(vmax, (int32_t)d, vl);
        vbool32_t mkeep = __riscv_vmand_mm_b32(mhit, mvalid, vl);

        vint32m1_t vval = __riscv_vadd_vx_i32m1(vmax, add, vl);
        vbool32_t mzero = __riscv_vmnot_m_b32(mkeep, vl);
        vint32m1_t vterm = __riscv_vmerge_vxm_i32m1(vval, 0, mzero, vl);

        vacc = __riscv_vadd_vv_i32m1_tu(vacc, vacc, vterm, vl);
        i += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int32_t out;
    __riscv_vse32_v_i32m1(&out, vsum, 1);
    return (int)out;
}
