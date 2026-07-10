/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6204
 * Dataset record id: teacher::codenet_aa3dd5928a42c757_simple_seed::whitelist_strict_v1
 * sample_id: codenet_aa3dd5928a42c757_simple_seed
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
int prog(const int *y, const int *m, int *out, int n){
    int sum = 0;
    for (int i = 0; i < n; ++i) {
        int yi = y[i];
        int mi = m[i];
        int add = (yi % 3 == 0 || mi % 2 == 1) ? 200 : 195;
        int v = yi + add;
        out[i] = v;
        sum += v;
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int prog(const int *y, const int *m, int *out, int n)
{
    if (n <= 0) {
        return 0;
    }

    const int32_t *py = (const int32_t *)y;
    const int32_t *pm = (const int32_t *)m;
    int32_t *pout = (int32_t *)out;

    const size_t n_u = (size_t)n;
    const size_t vlmax = __riscv_vsetvl_e32m4(n_u);
    vint32m4_t vacc = __riscv_vmv_v_x_i32m4(0, vlmax);

    size_t i = 0;
    while (i < n_u) {
        const size_t rem = n_u - i;
        const size_t take = (rem < vlmax) ? rem : vlmax;

        const vuint32m4_t vid = __riscv_vid_v_u32m4(vlmax);
        const vbool8_t active = __riscv_vmsltu_vx_u32m4_b8(vid, take, vlmax);

        const vint32m4_t vy = __riscv_vle32_v_i32m4_m(active, py + i, vlmax);
        const vint32m4_t vm = __riscv_vle32_v_i32m4_m(active, pm + i, vlmax);

        const vint32m4_t yrem = __riscv_vrem_vx_i32m4(vy, 3, vlmax);
        const vbool8_t y_div3 = __riscv_vmseq_vx_i32m4_b8(yrem, 0, vlmax);
        const vint32m4_t mrem = __riscv_vrem_vx_i32m4(vm, 2, vlmax);
        const vbool8_t m_mod2_1 = __riscv_vmseq_vx_i32m4_b8(mrem, 1, vlmax);
        const vbool8_t cond = __riscv_vmor_mm_b8(y_div3, m_mod2_1, vlmax);

        vint32m4_t v = __riscv_vadd_vx_i32m4(vy, 195, vlmax);
        v = __riscv_vadd_vx_i32m4_m(cond, v, 5, vlmax);

        __riscv_vse32_v_i32m4_m(active, pout + i, v, vlmax);
        vacc = __riscv_vadd_vv_i32m4_m(active, vacc, v, vlmax);

        i += vlmax;
    }

    const vint32m1_t vs = __riscv_vredsum_vs_i32m4_i32m1(vacc, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
    return (int)__riscv_vmv_x_s_i32m1_i32(vs);
}
