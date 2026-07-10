/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4030
 * Dataset record id: teacher::codenet_9b2d9d1a40a9c35c_variant_a::grounded_direct_v1
 * sample_id: codenet_9b2d9d1a40a9c35c_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
double eliminate_with_threshold_stride(double *a, int n, int pivot, int ld, double zero_band)
{
    double total_delta = 0.0;
    if (!a || n <= 0 || pivot < 0 || pivot >= n || ld < n) {
        return total_delta;
    }

    int pivot_base = pivot * ld;
    for (int row = 0; row < n; ++row) {
        if (row == pivot) {
            continue;
        }

        int row_base = row * ld;
        double factor = a[row_base + pivot];
        if (factor == 0.0) {
            continue;
        }

        for (int col = pivot + 1; col < n; ++col) {
            int idx = row_base + col;
            double old_value = a[idx];
            double updated = old_value - factor * a[pivot_base + col];

            if (updated < zero_band && updated > -zero_band) {
                updated = 0.0;
            }

            a[idx] = updated;
            double diff = old_value - updated;
            total_delta += (diff >= 0.0) ? diff : -diff;
        }

        a[row_base + pivot] = 0.0;
    }

    return total_delta;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double eliminate_with_threshold_stride(double *a, int n, int pivot, int ld, double zero_band)
{
    double total_delta = 0.0;
    if (!a || n <= 0 || pivot < 0 || pivot >= n || ld < n) {
        return total_delta;
    }

    const int pivot_base = pivot * ld;
    const int col_start = pivot + 1;

    if (col_start >= n) {
        for (int row = 0; row < n; ++row) {
            if (row == pivot) {
                continue;
            }
            const int row_base = row * ld;
            const double factor = a[row_base + pivot];
            if (factor == 0.0) {
                continue;
            }
            a[row_base + pivot] = 0.0;
        }
        return total_delta;
    }

    const size_t vlmax = __riscv_vsetvl_e64m1((size_t)(n - col_start));
    const vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    for (int row = 0; row < n; ++row) {
        if (row == pivot) {
            continue;
        }

        const int row_base = row * ld;
        const double factor = a[row_base + pivot];
        if (factor == 0.0) {
            continue;
        }

        vfloat64m1_t vdelta = vzero;

        int col = col_start;
        while (col < n) {
            const size_t vl = __riscv_vsetvl_e64m1((size_t)(n - col));
            double *row_ptr = a + row_base + col;
            const double *pivot_ptr = a + pivot_base + col;

            const vfloat64m1_t old_v = __riscv_vle64_v_f64m1(row_ptr, vl);
            const vfloat64m1_t piv_v = __riscv_vle64_v_f64m1(pivot_ptr, vl);
            const vfloat64m1_t prod_v = __riscv_vfmul_vf_f64m1(piv_v, factor, vl);
            vfloat64m1_t upd_v = __riscv_vfsub_vv_f64m1(old_v, prod_v, vl);

            const vfloat64m1_t abs_upd = __riscv_vfabs_v_f64m1(upd_v, vl);
            const vbool64_t small = __riscv_vmflt_vf_f64m1_b64(abs_upd, zero_band, vl);
            upd_v = __riscv_vfmerge_vfm_f64m1(upd_v, 0.0, small, vl);

            __riscv_vse64_v_f64m1(row_ptr, upd_v, vl);

            const vfloat64m1_t diff_v = __riscv_vfsub_vv_f64m1(old_v, upd_v, vl);
            const vfloat64m1_t abs_diff = __riscv_vfabs_v_f64m1(diff_v, vl);
            vdelta = __riscv_vfadd_vv_f64m1(vdelta, abs_diff, vl);

            col += (int)vl;
        }

        const vfloat64m1_t vred = __riscv_vfredosum_vs_f64m1_f64m1(vdelta, vzero, vlmax);
        double row_delta;
        __riscv_vse64_v_f64m1(&row_delta, vred, 1);
        total_delta += row_delta;

        a[row_base + pivot] = 0.0;
    }

    return total_delta;
}
