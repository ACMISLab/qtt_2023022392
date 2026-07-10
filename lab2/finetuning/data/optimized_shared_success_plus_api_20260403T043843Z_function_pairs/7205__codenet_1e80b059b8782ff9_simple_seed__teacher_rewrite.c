/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7205
 * Dataset record id: teacher::codenet_1e80b059b8782ff9_simple_seed::skeleton_first_v1
 * sample_id: codenet_1e80b059b8782ff9_simple_seed
 * split: val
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
void sunuke_ratio_array(const long long *restrict in, double *restrict out, int count) {
    int i = 0;
    while (i < count) {
        long long n = in[i];
        double ds = 0.0;
        long long nn = n;
        while (nn > 0) {
            ds += (double)(nn % 10);
            nn /= 10;
        }
        out[i] = (double)n / ds;
        i++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sunuke_ratio_array(const long long *restrict in, double *restrict out, int count)
{
    int i = 0;
    while (i < count) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(count - i));
        vint64m1_t vn = __riscv_vle64_v_i64m1((const int64_t *)(in + i), vl);

        vint64m1_t vten = __riscv_vmv_v_x_i64m1(10, vl);
        vint64m1_t work = __riscv_vmax_vx_i64m1(vn, 0, vl);
        vint64m1_t vsum = __riscv_vmv_v_x_i64m1(0, vl);

        while (1) {
            vbool64_t mpos = __riscv_vmsgt_vx_i64m1_b64(work, 0, vl);
            if (__riscv_vcpop_m_b64(mpos, vl) == 0) break;

            vint64m1_t vdig = __riscv_vrem_vv_i64m1(work, vten, vl);
            vsum = __riscv_vadd_vv_i64m1(vsum, vdig, vl);
            work = __riscv_vdiv_vv_i64m1(work, vten, vl);
        }

        vfloat64m1_t vx = __riscv_vfcvt_f_x_v_f64m1(vn, vl);
        vfloat64m1_t vds = __riscv_vfcvt_f_x_v_f64m1(vsum, vl);
        vfloat64m1_t vres = __riscv_vfdiv_vv_f64m1(vx, vds, vl);
        __riscv_vse64_v_f64m1(out + i, vres, vl);

        i += (int)vl;
    }
}
