/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4537
 * Dataset record id: teacher::codenet_af2b243ce86104ed_simple_seed::grounded_direct_v1
 * sample_id: codenet_af2b243ce86104ed_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
void gen_phase_roots(double *roots, int n, int inv){
    double denom = n > 0 ? (double)n : 1.0;
    double ang = 6.2831853071795864769 / denom * (inv ? -1.0 : 1.0);
    int m = n / 2;
    for(int i = 0; i < m; ++i) roots[i] = ang * (double)i;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void gen_phase_roots(double *roots, int n, int inv)
{
    double denom = n > 0 ? (double)n : 1.0;
    double ang = 6.2831853071795864769 / denom * (inv ? -1.0 : 1.0);
    int m = n / 2;

    for (int i = 0; i < m; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(m - i));
        vuint64m1_t vidx_u = __riscv_vid_v_u64m1(vl);
        vidx_u = __riscv_vadd_vx_u64m1(vidx_u, (unsigned long)i, vl);
        vfloat64m1_t vidx = __riscv_vfcvt_f_xu_v_f64m1(vidx_u, vl);
        vfloat64m1_t vout = __riscv_vfmul_vf_f64m1(vidx, ang, vl);
        __riscv_vse64_v_f64m1(roots + i, vout, vl);
        i += (int)vl;
    }
}
