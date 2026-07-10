/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1729
 * Dataset record id: teacher::codenet_3dd533f016ff9e6d_simple_seed::grounded_direct_v1
 * sample_id: codenet_3dd533f016ff9e6d_simple_seed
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
int simple_seed(const float *restrict in, float *restrict out, int n)
{
    for (int idx = 0; idx < n; ++idx)
    {
        int v = (int)in[idx];
        int is_prime = (v >= 2);

        if (v != 2)
            is_prime &= (v & 1);

        for (int i = 3; (long long)i * (long long)i <= (long long)v; i += 2)
            is_prime &= (v % i != 0);

        out[idx] = (float)is_prime;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(const float *restrict in, float *restrict out, int n)
{
    if (n <= 0) {
        return 0;
    }

    for (int idx = 0; idx < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - idx));

        vfloat32m1_t vin = __riscv_vle32_v_f32m1(in + idx, vl);
        vint32m1_t vv = __riscv_vfcvt_rtz_x_f_v_i32m1(vin, vl);

        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

        vbool32_t meq2 = __riscv_vmseq_vx_i32m1_b32(vv, 2, vl);
        vbool32_t mge2 = __riscv_vmsgt_vx_i32m1_b32(vv, 1, vl);
        vint32m1_t vand1 = __riscv_vand_vx_i32m1(vv, 1, vl);
        vbool32_t modd = __riscv_vmsne_vx_i32m1_b32(vand1, 0, vl);

        vint32m1_t veq2 = __riscv_vmerge_vvm_i32m1(vzero, vone, meq2, vl);
        vint32m1_t vodd = __riscv_vmerge_vvm_i32m1(vzero, vone, modd, vl);
        vint32m1_t vge2 = __riscv_vmerge_vvm_i32m1(vzero, vone, mge2, vl);

        vint32m1_t vis_prime =
            __riscv_vor_vv_i32m1(veq2, __riscv_vand_vv_i32m1(vge2, vodd, vl), vl);

        for (int d = 3;; d += 2) {
            int d2 = d * d;
            vbool32_t mprime = __riscv_vmsne_vx_i32m1_b32(vis_prime, 0, vl);
            vbool32_t mge_d2 = __riscv_vmsgt_vx_i32m1_b32(vv, d2 - 1, vl);
            vbool32_t mactive = __riscv_vmand_mm_b32(mprime, mge_d2, vl);
            if (__riscv_vcpop_m_b32(mactive, vl) == 0) {
                break;
            }

            vint32m1_t vrem = __riscv_vrem_vx_i32m1(vv, d, vl);
            vbool32_t mrem_nz = __riscv_vmsne_vx_i32m1_b32(vrem, 0, vl);
            vint32m1_t vrem_nz_i = __riscv_vmerge_vvm_i32m1(vzero, vone, mrem_nz, vl);
            vint32m1_t vrem_ok = __riscv_vmerge_vvm_i32m1(vone, vrem_nz_i, mactive, vl);
            vis_prime = __riscv_vand_vv_i32m1(vis_prime, vrem_ok, vl);
        }

        vfloat32m1_t vout = __riscv_vfcvt_f_x_v_f32m1(vis_prime, vl);
        __riscv_vse32_v_f32m1(out + idx, vout, vl);
        idx += (int)vl;
    }

    return 0;
}
