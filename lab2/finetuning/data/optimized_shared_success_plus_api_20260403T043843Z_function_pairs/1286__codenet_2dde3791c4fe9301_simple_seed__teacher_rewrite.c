/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1286
 * Dataset record id: teacher::codenet_2dde3791c4fe9301_simple_seed::grounded_direct_v1
 * sample_id: codenet_2dde3791c4fe9301_simple_seed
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
void codenet_simple_seed_fp_v1_simple_seed(double *restrict out, int n) {
    for (int i = 1; i <= n; ++i) {
        out[i - 1] = 0.0;
        int j = i;
        while (0 < j) {
            double t = (double)j * (1.0 / (double)i);
            out[i - 1] += t;
            --j;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void codenet_simple_seed_fp_v1_simple_seed(double *restrict out, int n)
{
    if (n <= 0) return;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));

        vuint64m1_t vidx = __riscv_vid_v_u64m1(vl);
        vfloat64m1_t v = __riscv_vfcvt_f_xu_v_f64m1(vidx, vl);
        v = __riscv_vfadd_vf_f64m1(v, (double)i + 2.0, vl);
        v = __riscv_vfmul_vf_f64m1(v, 0.5, vl);
        __riscv_vse64_v_f64m1(out + i, v, vl);

        i += (int)vl;
    }
}
