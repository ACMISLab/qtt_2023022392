/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3200
 * Dataset record id: teacher::codenet_79536264ade17089_variant_b::grounded_direct_v1
 * sample_id: codenet_79536264ade17089_variant_b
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
void fold_active_rows_into_multiples(const double *matrix, double *out, const int *active, int rows, int cols) {
    if (!matrix || !out || !active || rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int base = r * cols;
        for (int c = 0; c < cols; ++c) {
            out[base + c] = matrix[base + c];
        }
    }

    for (int i = 1; i < rows; ++i) {
        if (active[i] == 0) {
            continue;
        }

        int src_base = i * cols;
        for (int j = i * 2; j < rows; j += i) {
            int dst_base = j * cols;
            for (int cb = 0; cb < cols; cb += 8) {
                int end = cb + 8;
                if (end > cols) {
                    end = cols;
                }
                for (int k = cb; k < end; ++k) {
                    out[dst_base + k] += matrix[src_base + k];
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void fold_active_rows_into_multiples(const double *matrix, double *out, const int *active, int rows, int cols)
{
    if (!matrix || !out || !active || rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int base = r * cols;
        const double *src_row = matrix + base;
        double *dst_row = out + base;
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(cols - c));
            vfloat64m1_t v = __riscv_vle64_v_f64m1(src_row + c, vl);
            __riscv_vse64_v_f64m1(dst_row + c, v, vl);
            c += (int)vl;
        }
    }

    for (int i = 1; i < rows; ++i) {
        if (active[i] == 0) {
            continue;
        }

        int src_base = i * cols;
        const double *src_row = matrix + src_base;
        for (int j = i * 2; j < rows; j += i) {
            int dst_base = j * cols;
            double *dst_row = out + dst_base;
            int c = 0;
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(cols - c));
                vfloat64m1_t vdst = __riscv_vle64_v_f64m1(dst_row + c, vl);
                vfloat64m1_t vsrc = __riscv_vle64_v_f64m1(src_row + c, vl);
                vfloat64m1_t vsum = __riscv_vfadd_vv_f64m1(vdst, vsrc, vl);
                __riscv_vse64_v_f64m1(dst_row + c, vsum, vl);
                c += (int)vl;
            }
        }
    }
}
