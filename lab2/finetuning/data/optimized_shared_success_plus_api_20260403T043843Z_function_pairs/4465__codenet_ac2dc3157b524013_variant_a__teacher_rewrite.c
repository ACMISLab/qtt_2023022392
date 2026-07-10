/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4465
 * Dataset record id: teacher::codenet_ac2dc3157b524013_variant_a::grounded_direct_v1
 * sample_id: codenet_ac2dc3157b524013_variant_a
 * split: train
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
void strided_matvec_gate_update(const double *matrix, const double *vector, double *state, int rows, int cols, int row_stride, double scale, double gate) {
    if (!matrix || !vector || !state || rows <= 0 || cols <= 0 || row_stride < cols) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        double acc = 0.0;
        int base = r * row_stride;

        for (int c = 0; c < cols; ++c) {
            acc += matrix[base + c] * vector[c];
        }

        if (acc > gate) {
            state[r] = scale * acc + (1.0 - scale) * state[r];
        } else {
            state[r] -= 0.5 * acc;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void strided_matvec_gate_update(const double *matrix, const double *vector, double *state, int rows, int cols, int row_stride, double scale, double gate)
{
    if (!matrix || !vector || !state || rows <= 0 || cols <= 0 || row_stride < cols) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        const double *row = matrix + (long)r * row_stride;

        size_t vl_init = __riscv_vsetvl_e64m1((size_t)cols);
        vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vl_init);

        for (int c = 0; c < cols; ) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(cols - c));
            vfloat64m1_t va = __riscv_vle64_v_f64m1(row + c, vl);
            vfloat64m1_t vb = __riscv_vle64_v_f64m1(vector + c, vl);
            vacc = __riscv_vfmacc_vv_f64m1(vacc, va, vb, vl);
            c += (int)vl;
        }

        size_t vl_red = __riscv_vsetvl_e64m1(vl_init);
        vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vl_red);
        vfloat64m1_t vres = __riscv_vfredosum_vs_f64m1_f64m1(vacc, vzero, vl_red);
        double acc = (double)__riscv_vfmv_f_s_f64m1_f64(vres);

        if (acc > gate) {
            state[r] = scale * acc + (1.0 - scale) * state[r];
        } else {
            state[r] -= 0.5 * acc;
        }
    }
}
