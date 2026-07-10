/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5854
 * Dataset record id: teacher::codenet_f6300b2855ede46e_simple_seed::grounded_direct_v1
 * sample_id: codenet_f6300b2855ede46e_simple_seed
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
void ndivs_simple_seed(const long long *restrict in, float *restrict out, int n) {
  for (int i = 0; i < n; ++i) {
    long long x = in[i];
    double s = 0.0;
    for (long long k = x; k; k /= 10) s += (double)(k % 10);
    out[i] = (float)((double)x / s);
  }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void ndivs_simple_seed(const long long *restrict in, float *restrict out, int n)
{
    if (n <= 0) return;

    const int64_t *pin = (const int64_t *)in;

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e64m2((size_t)(n - i));

        vint64m2_t vx = __riscv_vle64_v_i64m2(pin + i, vl);
        vint64m2_t vk = vx;
        vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vl);

        vbool32_t m = __riscv_vmsne_vx_i64m2_b32(vk, 0, vl);
        while (__riscv_vcpop_m_b32(m, vl) != 0) {
            vint64m2_t vrem = __riscv_vrem_vx_i64m2_m(m, vk, 10, vl);
            vsum = __riscv_vadd_vv_i64m2_m(m, vsum, vrem, vl);
            vk = __riscv_vdiv_vx_i64m2_m(m, vk, 10, vl);
            m = __riscv_vmsne_vx_i64m2_b32(vk, 0, vl);
        }

        vfloat64m2_t vxd = __riscv_vfcvt_f_x_v_f64m2(vx, vl);
        vfloat64m2_t vsd = __riscv_vfcvt_f_x_v_f64m2(vsum, vl);
        vfloat64m2_t vq = __riscv_vfdiv_vv_f64m2(vxd, vsd, vl);
        vfloat32m1_t vout = __riscv_vfncvt_f_f_w_f32m1(vq, vl);
        __riscv_vse32_v_f32m1(out + i, vout, vl);

        i += (int)vl;
    }
}
