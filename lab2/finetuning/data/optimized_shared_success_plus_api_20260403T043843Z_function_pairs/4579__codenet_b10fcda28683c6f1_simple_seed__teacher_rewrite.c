/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4579
 * Dataset record id: teacher::codenet_b10fcda28683c6f1_simple_seed::grounded_direct_v1
 * sample_id: codenet_b10fcda28683c6f1_simple_seed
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
double update_dp_row_sum(const double *arr, const double *dp_prev, double *dp_cur, int n, int i) {
    double a = arr[i - 1];
    double oma = 1.0 - a;
    double sum = 0.0;

    dp_cur[0] = oma * dp_prev[0];
    sum += dp_cur[0];

    for (int j = 1; j <= n; ++j) {
        double v = a * dp_prev[j - 1] + oma * dp_prev[j];
        dp_cur[j] = v;
        sum += v;
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double update_dp_row_sum(const double *arr, const double *dp_prev, double *dp_cur, int n, int i)
{
    double a = arr[i - 1];
    double oma = 1.0 - a;
    double sum = 0.0;

    {
        uintptr_t prev_start = (uintptr_t)dp_prev;
        uintptr_t prev_end = prev_start + (uintptr_t)((size_t)(n + 1) * sizeof(double));
        uintptr_t cur_start = (uintptr_t)dp_cur;
        uintptr_t cur_end = cur_start + (uintptr_t)((size_t)(n + 1) * sizeof(double));
        if (!(cur_end <= prev_start || prev_end <= cur_start)) {
            dp_cur[0] = oma * dp_prev[0];
            sum += dp_cur[0];
            for (int j = 1; j <= n; ++j) {
                double v = a * dp_prev[j - 1] + oma * dp_prev[j];
                dp_cur[j] = v;
                sum += v;
            }
            return sum;
        }
    }

    dp_cur[0] = oma * dp_prev[0];
    sum += dp_cur[0];

    if (n >= 1) {
        const size_t vl = __riscv_vsetvl_e64m1((size_t)n);
        vfloat64m1_t vsum = __riscv_vfmv_v_f_f64m1(0.0, vl);

        vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vl);
        vuint64m1_t vid = __riscv_vid_v_u64m1(vl);

        for (int j = 1; j <= n; j += (int)vl) {
            size_t remaining = (size_t)(n - j + 1);
            if (remaining > vl) {
                remaining = vl;
            }

            vbool64_t m = __riscv_vmsltu_vx_u64m1_b64(vid, remaining, vl);
            vfloat64m1_t vprev0 = __riscv_vle64_v_f64m1_m(m, dp_prev + (j - 1), vl);
            vfloat64m1_t vprev1 = __riscv_vle64_v_f64m1_m(m, dp_prev + j, vl);
            vprev0 = __riscv_vmerge_vvm_f64m1(vzero, vprev0, m, vl);
            vprev1 = __riscv_vmerge_vvm_f64m1(vzero, vprev1, m, vl);

            vfloat64m1_t vout = __riscv_vfmul_vf_f64m1(vprev1, oma, vl);
            vout = __riscv_vfmacc_vf_f64m1(vout, a, vprev0, vl);
            __riscv_vse64_v_f64m1_m(m, dp_cur + j, vout, vl);

            vsum = __riscv_vfadd_vv_f64m1(vsum, vout, vl);
        }

        sum += __riscv_vfmv_f_s_f64m1_f64(__riscv_vfredusum_vs_f64m1_f64m1(vsum, vzero, vl));
    }

    return sum;
}
