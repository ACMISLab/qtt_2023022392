/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5035
 * Dataset record id: teacher::codenet_c5251991376173ea_simple_seed::grounded_direct_v1
 * sample_id: codenet_c5251991376173ea_simple_seed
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
void ki(float *restrict out, const float *restrict a, int n) {
    for (int i = 0; i < n; ++i) {
        double av = (double)a[i];
        int m = (av >= 1.0 && av == av && av <= 2147483647.0) ? (int)av : 0;
        double su = (double)m * (double)(m + 1) * 0.5;
        out[i] = (float)(su / av);
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void ki(float *restrict out, const float *restrict a, int n)
{
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vfloat32m1_t va = __riscv_vle32_v_f32m1(a + i, vl);
        vfloat64m2_t vad = __riscv_vfwcvt_f_f_v_f64m2(va, vl);

        vbool32_t m_valid = __riscv_vmfge_vf_f64m2_b32(vad, 1.0, vl);
        m_valid = __riscv_vmand_mm_b32(m_valid, __riscv_vmfeq_vv_f64m2_b32(vad, vad, vl), vl);
        m_valid = __riscv_vmand_mm_b32(m_valid, __riscv_vmfle_vf_f64m2_b32(vad, 2147483647.0, vl), vl);

        vint32m1_t vzero_i32 = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vm_raw = __riscv_vfcvt_rtz_x_f_v_i32m1(va, vl);
        vint32m1_t vm = __riscv_vmerge_vvm_i32m1(vzero_i32, vm_raw, m_valid, vl);
        vint32m1_t vm1 = __riscv_vadd_vx_i32m1(vm, 1, vl);

        vfloat64m2_t vm_d = __riscv_vfwcvt_f_x_v_f64m2(vm, vl);
        vfloat64m2_t vm1_d = __riscv_vfwcvt_f_x_v_f64m2(vm1, vl);

        vfloat64m2_t vsu = __riscv_vfmul_vv_f64m2(vm_d, vm1_d, vl);
        vsu = __riscv_vfmul_vf_f64m2(vsu, 0.5, vl);

        vfloat64m2_t vout_d = __riscv_vfdiv_vv_f64m2(vsu, vad, vl);
        vfloat32m1_t vout = __riscv_vfncvt_f_f_w_f32m1(vout_d, vl);
        __riscv_vse32_v_f32m1(out + i, vout, vl);
        i += (int)vl;
    }
}
