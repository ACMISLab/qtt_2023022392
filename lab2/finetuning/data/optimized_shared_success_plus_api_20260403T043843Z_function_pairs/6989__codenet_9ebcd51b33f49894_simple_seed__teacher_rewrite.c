/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6989
 * Dataset record id: teacher::codenet_9ebcd51b33f49894_simple_seed::grounded_direct_v1
 * sample_id: codenet_9ebcd51b33f49894_simple_seed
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
double ave_sum_div_n_f64(const float *restrict nums, int n) {
    double ave;
    double s1 = 0.0;
    if (n <= 0) return 0.0;
    for (int i = 0; i < n; ++i) {
        s1 += (double)nums[i];
    }
    ave = s1 / (double)n;
    return ave;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double ave_sum_div_n_f64(const float *restrict nums, int n)
{
    if (n <= 0) return 0.0;

    int i = 0;
    size_t vlmax = __riscv_vsetvl_e32mf2((size_t)n);
    vfloat64m1_t vsum = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    for (; i + (int)vlmax <= n; i += (int)vlmax) {
        vfloat32mf2_t v = __riscv_vle32_v_f32mf2(nums + i, vlmax);
        vfloat64m1_t w = __riscv_vfwcvt_f_f_v_f64m1(v, vlmax);
        vsum = __riscv_vfadd_vv_f64m1(vsum, w, vlmax);
    }

    vfloat64m1_t z = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    vfloat64m1_t red = __riscv_vfredosum_vs_f64m1_f64m1(vsum, z, vlmax);
    double sum;
    __riscv_vse64_v_f64m1(&sum, red, 1);

    for (; i < n; ++i) {
        sum += (double)nums[i];
    }

    return sum / (double)n;
}
