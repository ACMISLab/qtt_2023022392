/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1479
 * Dataset record id: teacher::codenet_35307bf62a13c588_simple_seed::grounded_direct_v1
 * sample_id: codenet_35307bf62a13c588_simple_seed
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
double codenet_simple_seed_fp_v1_simple_seed(const float *restrict data, int Cmin, int *restrict r_out)
{
    if (Cmin <= 0) {
        if (r_out) *r_out = 0;
        return 0.0;
    }

    float last = data[0];
    int r = 0;
    double sum = 0.0;

    for (int i = 0; i < Cmin; i++) {
        float x = data[i];
        r = (last == x) ? (r + 1) : 1;
        last = x;
        sum += (double)x;
    }

    if (r_out) *r_out = r;
    return sum / (double)Cmin;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double codenet_simple_seed_fp_v1_simple_seed(const float *restrict data, int Cmin,
                                             int *restrict r_out)
{
    if (Cmin <= 0) {
        if (r_out) {
            *r_out = 0;
        }
        return 0.0;
    }

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vfloat32m1_t vsum = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

    for (int i = 0; i < Cmin;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(Cmin - i));
        vfloat32m1_t vx = __riscv_vle32_v_f32m1(data + i, vl);
        vsum = __riscv_vfadd_vv_f32m1(vsum, vx, vl);
        i += (int)vl;
    }

    __riscv_vsetvl_e32m1(vlmax);
    vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    vfloat32m1_t vred = __riscv_vfredusum_vs_f32m1_f32m1(vsum, vzero, vlmax);

    float sum_f = 0.0f;
    size_t vl1 = __riscv_vsetvl_e32m1((size_t)1);
    __riscv_vse32_v_f32m1(&sum_f, vred, vl1);
    double sum = (double)sum_f;

    float last = data[Cmin - 1];
    int r = 1;
    for (int j = Cmin - 2; j >= 0; --j) {
        if (data[j] == last) {
            r++;
        } else {
            break;
        }
    }

    if (r_out) {
        *r_out = r;
    }
    return sum / (double)Cmin;
}
