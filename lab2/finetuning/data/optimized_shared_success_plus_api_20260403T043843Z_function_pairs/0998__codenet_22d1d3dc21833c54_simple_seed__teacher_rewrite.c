/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0998
 * Dataset record id: teacher::codenet_22d1d3dc21833c54_simple_seed::grounded_direct_v1
 * sample_id: codenet_22d1d3dc21833c54_simple_seed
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
void ck_keta(const long long *restrict x, float *restrict keta_out, int n){
    for(int i = 0; i < n; ++i){
        long long keta = 1;
        double d_x = (double)x[i];
        while(d_x >= 10.0){
            d_x = d_x / 10.0;
            keta++;
        }
        keta_out[i] = (float)keta;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void ck_keta(const long long *restrict x, float *restrict keta_out, int n)
{
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));

        vint64m1_t vx = __riscv_vle64_v_i64m1((const int64_t *)x + i, vl);
        vfloat64m1_t vd = __riscv_vfcvt_f_x_v_f64m1(vx, vl);
        vfloat32mf2_t vketa = __riscv_vfmv_v_f_f32mf2(1.0f, vl);

        vbool64_t m = __riscv_vmfge_vf_f64m1_b64(vd, 10.0, vl);
        while (__riscv_vcpop_m_b64(m, vl) != 0) {
            vd = __riscv_vfdiv_vf_f64m1_m(m, vd, 10.0, vl);
            vketa = __riscv_vfadd_vf_f32mf2_m(m, vketa, 1.0f, vl);
            m = __riscv_vmfge_vf_f64m1_b64(vd, 10.0, vl);
        }

        __riscv_vse32_v_f32mf2(keta_out + i, vketa, vl);
        i += (int)vl;
    }
}
