/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7117
 * Dataset record id: teacher::codenet_d688036ff243b6c8_variant_a::grounded_direct_v1
 * sample_id: codenet_d688036ff243b6c8_variant_a
 * split: val
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: mat2d_fp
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
double smooth_first_column_reduce(const double *matrix, int rows, int cols, double *scratch, double damp) {
    if (!matrix || !scratch || rows <= 0 || cols <= 0) {
        return 0.0;
    }

    if (damp < 0.0) {
        damp = 0.0;
    } else if (damp > 1.0) {
        damp = 1.0;
    }

    for (int i = 0; i < rows; ++i) {
        double v = matrix[i * cols];
        if (i == 0) {
            scratch[i] = v;
        } else if (v < scratch[i - 1]) {
            scratch[i] = damp * scratch[i - 1] + (1.0 - damp) * v;
        } else {
            scratch[i] = v;
        }
    }

    double sum = 0.0;
    for (int i = 0; i < rows; ++i) {
        sum += scratch[i];
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double smooth_first_column_reduce(const double *matrix, int rows, int cols, double *scratch, double damp)
{
    if (!matrix || !scratch || rows <= 0 || cols <= 0) {
        return 0.0;
    }

    if (damp < 0.0) {
        damp = 0.0;
    } else if (damp > 1.0) {
        damp = 1.0;
    }

    const double one_minus_damp = 1.0 - damp;
    for (int i = 0; i < rows; ++i) {
        double v = matrix[i * cols];
        if (i == 0) {
            scratch[i] = v;
        } else if (v < scratch[i - 1]) {
            scratch[i] = damp * scratch[i - 1] + one_minus_damp * v;
        } else {
            scratch[i] = v;
        }
    }

    const size_t vlmax = __riscv_vsetvl_e64m1((size_t)rows);
    vfloat64m1_t v_acc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    int idx = 0;
    while (idx < rows) {
        const size_t vl = __riscv_vsetvl_e64m1((size_t)(rows - idx));
        vfloat64m1_t v = __riscv_vle64_v_f64m1(scratch + idx, vl);
        v_acc = __riscv_vfadd_vv_f64m1(v_acc, v, vl);
        idx += (int)vl;
    }

    const size_t vl1 = __riscv_vsetvl_e64m1(1);
    const vfloat64m1_t v0 = __riscv_vfmv_v_f_f64m1(0.0, vl1);
    const vfloat64m1_t v_sum = __riscv_vfredusum_vs_f64m1_f64m1(v_acc, v0, vlmax);
    double sum;
    __riscv_vse64_v_f64m1(&sum, v_sum, vl1);
    return sum;
}
