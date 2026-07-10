/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5025
 * Dataset record id: teacher::codenet_c4d673d810a7fe59_simple_seed::grounded_direct_v1
 * sample_id: codenet_c4d673d810a7fe59_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: vec1d_fp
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
void rvv_simple_seed_fp_v1(const float *restrict dp_row,
                           const float *restrict dp2_row,
                           int a,
                           int b,
                           double *restrict out_ans,
                           double *restrict out_ans2)
{
    float temp = -1.0f;
    double ans = 0.0;
    double ans2 = 0.0;
    int num = a;

    for (int i = a; i <= b; ++i)
    {
        if (temp * (float)i < dp_row[i] * (float)num)
        {
            num = i;
            temp = dp_row[num];
        }
        if (temp * (float)i == dp_row[i] * (float)num)
        {
            ans2 += (double)dp2_row[i];
        }
    }

    ans = (double)temp / (double)num;
    *out_ans = ans;
    *out_ans2 = ans2;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void rvv_simple_seed_fp_v1(const float *restrict dp_row, const float *restrict dp2_row, int a, int b, double *restrict out_ans, double *restrict out_ans2)
{
    float temp = -1.0f;
    double ans = 0.0;
    double ans2_scalar = 0.0;
    int num = a;

    size_t vlmax64 = __riscv_vsetvlmax_e64m1();
    vfloat64m1_t vzero64 = __riscv_vfmv_v_f_f64m1(0.0, vlmax64);
    vfloat64m1_t vans2_acc = vzero64;

    int i = a;
    while (i <= b) {
        size_t n = (size_t)(b - i + 1);
        size_t vl = __riscv_vsetvl_e32mf2(n);

        vuint32mf2_t voff = __riscv_vid_v_u32mf2(vl);
        vuint32mf2_t vidx = __riscv_vadd_vx_u32mf2(voff, (unsigned int)i, vl);
        vfloat32mf2_t vfidx = __riscv_vfcvt_f_xu_v_f32mf2(vidx, vl);

        vfloat32mf2_t vrow = __riscv_vle32_v_f32mf2(dp_row + i, vl);
        vfloat32mf2_t vleft = __riscv_vfmul_vf_f32mf2(vfidx, temp, vl);
        vfloat32mf2_t vright = __riscv_vfmul_vf_f32mf2(vrow, (float)num, vl);

        vbool64_t m_update = __riscv_vmflt_vv_f32mf2_b64(vleft, vright, vl);
        long first = __riscv_vfirst_m_b64(m_update, vl);

        if (first < 0) {
            vbool64_t m_eq = __riscv_vmfeq_vv_f32mf2_b64(vleft, vright, vl);
            vfloat32mf2_t vdp2 = __riscv_vle32_v_f32mf2(dp2_row + i, vl);
            vfloat32mf2_t vzero32 = __riscv_vfmv_v_f_f32mf2(0.0f, vl);
            vfloat32mf2_t vsel = __riscv_vmerge_vvm_f32mf2(vzero32, vdp2, m_eq, vl);

            size_t vl64 = __riscv_vsetvl_e64m1(vl);
            vfloat64m1_t vsel64 = __riscv_vfwcvt_f_f_v_f64m1(vsel, vl64);
            vans2_acc = __riscv_vfadd_vv_f64m1(vans2_acc, vsel64, vl64);

            i += (int)vl;
            continue;
        }

        if (first > 0) {
            size_t prefix = (size_t)first;
            size_t vlp = __riscv_vsetvl_e32mf2(prefix);

            vuint32mf2_t poff = __riscv_vid_v_u32mf2(vlp);
            vuint32mf2_t pidx = __riscv_vadd_vx_u32mf2(poff, (unsigned int)i, vlp);
            vfloat32mf2_t pfidx = __riscv_vfcvt_f_xu_v_f32mf2(pidx, vlp);

            vfloat32mf2_t prow = __riscv_vle32_v_f32mf2(dp_row + i, vlp);
            vfloat32mf2_t pleft = __riscv_vfmul_vf_f32mf2(pfidx, temp, vlp);
            vfloat32mf2_t pright = __riscv_vfmul_vf_f32mf2(prow, (float)num, vlp);

            vbool64_t m_eq = __riscv_vmfeq_vv_f32mf2_b64(pleft, pright, vlp);
            vfloat32mf2_t vdp2 = __riscv_vle32_v_f32mf2(dp2_row + i, vlp);
            vfloat32mf2_t vzero32 = __riscv_vfmv_v_f_f32mf2(0.0f, vlp);
            vfloat32mf2_t vsel = __riscv_vmerge_vvm_f32mf2(vzero32, vdp2, m_eq, vlp);

            size_t vl64 = __riscv_vsetvl_e64m1(vlp);
            vfloat64m1_t vsel64 = __riscv_vfwcvt_f_f_v_f64m1(vsel, vl64);
            vans2_acc = __riscv_vfadd_vv_f64m1(vans2_acc, vsel64, vl64);

            i += (int)prefix;
        }

        {
            float row = dp_row[i];
            float row2 = dp2_row[i];
            float fidx = (float)i;
            if (temp * fidx < row * (float)num) {
                num = i;
                temp = row;
            }
            if (temp * fidx == row * (float)num) {
                ans2_scalar += (double)row2;
            }
            i++;
        }
    }

    vfloat64m1_t vans2_red = __riscv_vfredusum_vs_f64m1_f64m1(vans2_acc, vzero64, vlmax64);
    size_t vl1 = __riscv_vsetvl_e64m1(1);
    double tmp[1];
    __riscv_vse64_v_f64m1(tmp, vans2_red, vl1);
    double ans2 = tmp[0] + ans2_scalar;

    ans = (double)temp / (double)num;
    *out_ans = ans;
    *out_ans2 = ans2;
}
