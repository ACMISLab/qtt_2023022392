/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5957
 * Dataset record id: teacher::codenet_ff4e60e1cf6109f3_simple_seed::grounded_direct_v1
 * sample_id: codenet_ff4e60e1cf6109f3_simple_seed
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
void codenet_simple_seed_fp_v1(int n, float *restrict flags, double *restrict ratio_out) {
    if (n <= 0) {
        ratio_out[0] = 0.0;
        return;
    }

    double cnt = 0.0;
    for (int j = 1; j <= n; ++j) {
        float flag = (float)(j & 1);
        flags[j - 1] = flag;
        cnt += (double)flag;
    }

    ratio_out[0] = cnt / (double)n;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void codenet_simple_seed_fp_v1(int n, float *restrict flags, double *restrict ratio_out)
{
    if (n <= 0) {
        ratio_out[0] = 0.0;
        return;
    }

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vj = __riscv_vadd_vx_u32m1(vid, (uint32_t)(i + 1), vl);
        vuint32m1_t vpar = __riscv_vand_vx_u32m1(vj, 1u, vl);
        vfloat32m1_t vflag = __riscv_vfcvt_f_xu_v_f32m1(vpar, vl);
        __riscv_vse32_v_f32m1(flags + i, vflag, vl);
        i += (int)vl;
    }

    double cnt = (double)(((long long)n + 1LL) >> 1);
    ratio_out[0] = cnt / (double)n;
}
