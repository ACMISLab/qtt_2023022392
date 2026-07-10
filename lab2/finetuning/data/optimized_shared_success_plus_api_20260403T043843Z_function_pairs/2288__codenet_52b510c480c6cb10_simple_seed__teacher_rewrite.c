/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2288
 * Dataset record id: teacher::codenet_52b510c480c6cb10_simple_seed::grounded_direct_v1
 * sample_id: codenet_52b510c480c6cb10_simple_seed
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
void codenet_simple_seed_fp_v1(const float *restrict in, float *restrict out, int n) {
    int i = 0;
    while (i < n) {
        int N = (int)in[i];
        int is_prime = 1;

        if (N <= 1) {
            is_prime = 0;
        } else if (N == 2) {
            is_prime = 1;
        } else if ((N & 1) == 0) {
            is_prime = 0;
        } else {
            int f = 3;
            while (is_prime && (long long)f * (long long)f <= (long long)N) {
                if (N % f == 0) is_prime = 0;
                f += 2;
            }
        }

        out[i] = is_prime ? 1.0f : 0.0f;
        i++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void codenet_simple_seed_fp_v1(const float *restrict in, float *restrict out, int n)
{
    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vfloat32m1_t vin = __riscv_vle32_v_f32m1(in + i, vl);
        vint32m1_t vN = __riscv_vfcvt_rtz_x_f_v_i32m1(vin, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vprime = vzero;

        vbool32_t m_eq2 = __riscv_vmseq_vx_i32m1_b32(vN, 2, vl);
        vprime = __riscv_vmerge_vxm_i32m1(vprime, 1, m_eq2, vl);

        vint32m1_t vN_and1 = __riscv_vand_vx_i32m1(vN, 1, vl);
        vbool32_t m_odd = __riscv_vmseq_vx_i32m1_b32(vN_and1, 1, vl);
        vbool32_t m_gt2 = __riscv_vmsgt_vx_i32m1_b32(vN, 2, vl);

        vint32m1_t vodd = __riscv_vmerge_vxm_i32m1(vzero, 1, m_odd, vl);
        vint32m1_t vgt2 = __riscv_vmerge_vxm_i32m1(vzero, 1, m_gt2, vl);
        vint32m1_t vodd_gt2 = __riscv_vand_vv_i32m1(vodd, vgt2, vl);
        vbool32_t m_odd_gt2 = __riscv_vmsne_vx_i32m1_b32(vodd_gt2, 0, vl);
        vprime = __riscv_vmerge_vxm_i32m1(vprime, 1, m_odd_gt2, vl);

        for (int f = 3; f <= 46340; f += 2) {
            int ff = f * f;

            vbool32_t m_ge = __riscv_vmsge_vx_i32m1_b32(vN, ff, vl);
            vint32m1_t vge = __riscv_vmerge_vxm_i32m1(vzero, 1, m_ge, vl);
            vint32m1_t vactive = __riscv_vand_vv_i32m1(vprime, vge, vl);
            vbool32_t m_active = __riscv_vmsne_vx_i32m1_b32(vactive, 0, vl);
            if (__riscv_vfirst_m_b32(m_active, vl) < 0) {
                break;
            }

            vint32m1_t vq = __riscv_vdiv_vx_i32m1(vN, f, vl);
            vint32m1_t vrem =
                __riscv_vsub_vv_i32m1(vN, __riscv_vmul_vx_i32m1(vq, f, vl), vl);

            vbool32_t m_rem0 = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);
            vint32m1_t vrem0 = __riscv_vmerge_vxm_i32m1(vzero, 1, m_rem0, vl);
            vint32m1_t vkill = __riscv_vand_vv_i32m1(vactive, vrem0, vl);
            vbool32_t m_kill = __riscv_vmsne_vx_i32m1_b32(vkill, 0, vl);
            vprime = __riscv_vmerge_vxm_i32m1(vprime, 0, m_kill, vl);
        }

        vfloat32m1_t vout =
            __riscv_vfcvt_f_x_v_f32m1(vprime, vl);
        __riscv_vse32_v_f32m1(out + i, vout, vl);

        i += (int)vl;
    }
}
