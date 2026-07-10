/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4523
 * Dataset record id: teacher::codenet_aedbe11d9d1daa1a_variant_b::grounded_direct_v1
 * sample_id: codenet_aedbe11d9d1daa1a_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
void build_point_neighborhood_matrix(const double *points, int n, int radius, double *X, int *Y) {
    if (n <= 0) {
        return;
    }
    if (radius < 1) {
        radius = 1;
    }

    double global_energy = 0.0;

    for (int i = 0; i < n; ++i) {
        int left = i - radius;
        int right = i + radius;
        if (left < 0) {
            left = 0;
        }
        if (right >= n) {
            right = n - 1;
        }

        int count = right - left + 1;
        double sum_x = 0.0;
        double sum_y = 0.0;

        for (int j = left; j <= right; ++j) {
            sum_x += points[j * 2];
            sum_y += points[j * 2 + 1];
        }

        double mean_x = sum_x / (double)count;
        double mean_y = sum_y / (double)count;

        double cov_xx = 0.0;
        double cov_xy = 0.0;
        double cov_yy = 0.0;
        double energy = 0.0;

        for (int j = left; j <= right; ++j) {
            double dx = points[j * 2] - mean_x;
            double dy = points[j * 2 + 1] - mean_y;
            cov_xx += dx * dx;
            cov_xy += dx * dy;
            cov_yy += dy * dy;
            energy += dx * dx + dy * dy;
        }

        cov_xx /= (double)count;
        cov_xy /= (double)count;
        cov_yy /= (double)count;
        energy /= (double)count;

        int row = i * 6;
        X[row] = mean_x;
        X[row + 1] = mean_y;
        X[row + 2] = cov_xx;
        X[row + 3] = cov_xy;
        X[row + 4] = cov_yy;
        X[row + 5] = energy;

        global_energy += energy;
    }

    double avg_energy = global_energy / (double)n;

    for (int i = 0; i < n; ++i) {
        int row = i * 6;
        double anisotropy = X[row + 2] - X[row + 4];
        double cross = X[row + 3];

        int label = 0;
        if (X[row + 5] > avg_energy) {
            label = 1;
        }
        if (anisotropy * anisotropy < cross * cross) {
            label += 1;
        }
        Y[i] = label;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_point_neighborhood_matrix(const double *points, int n, int radius, double *X, int *Y)
{
    if (n <= 0) {
        return;
    }
    if (radius < 1) {
        radius = 1;
    }
    double global_energy = 0.0;
    const ptrdiff_t byte_stride = (ptrdiff_t)2 * (ptrdiff_t)sizeof(double);

    for (int i = 0; i < n; ++i) {
        int left = i - radius;
        int right = i + radius;
        if (left < 0) {
            left = 0;
        }
        if (right >= n) {
            right = n - 1;
        }

        int count = right - left + 1;
        size_t vl = __riscv_vsetvl_e64m1((size_t)count);
        vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vl);
        vfloat64m1_t vsx = vzero;
        vfloat64m1_t vsy = vzero;

        int j = 0;
        for (; j + (int)vl <= count; j += (int)vl) {
            const double *base = points + (ptrdiff_t)2 * (ptrdiff_t)(left + j);
            vfloat64m1_t vx = __riscv_vlse64_v_f64m1(base, byte_stride, vl);
            vfloat64m1_t vy = __riscv_vlse64_v_f64m1(base + 1, byte_stride, vl);
            vsx = __riscv_vfadd_vv_f64m1(vsx, vx, vl);
            vsy = __riscv_vfadd_vv_f64m1(vsy, vy, vl);
        }

        vfloat64m1_t vrsx = __riscv_vfredusum_vs_f64m1_f64m1(vsx, vzero, vl);
        vfloat64m1_t vrsy = __riscv_vfredusum_vs_f64m1_f64m1(vsy, vzero, vl);
        double sum_x = __riscv_vfmv_f_s_f64m1_f64(vrsx);
        double sum_y = __riscv_vfmv_f_s_f64m1_f64(vrsy);

        for (; j < count; ++j) {
            const int idx = left + j;
            sum_x += points[idx * 2];
            sum_y += points[idx * 2 + 1];
        }

        double mean_x = sum_x / (double)count;
        double mean_y = sum_y / (double)count;

        vfloat64m1_t vxx = vzero;
        vfloat64m1_t vxy = vzero;
        vfloat64m1_t vyy = vzero;
        vfloat64m1_t ven = vzero;

        j = 0;
        for (; j + (int)vl <= count; j += (int)vl) {
            const double *base = points + (ptrdiff_t)2 * (ptrdiff_t)(left + j);
            vfloat64m1_t vx = __riscv_vlse64_v_f64m1(base, byte_stride, vl);
            vfloat64m1_t vy = __riscv_vlse64_v_f64m1(base + 1, byte_stride, vl);

            vfloat64m1_t vdx = __riscv_vfadd_vf_f64m1(vx, -mean_x, vl);
            vfloat64m1_t vdy = __riscv_vfadd_vf_f64m1(vy, -mean_y, vl);

            vfloat64m1_t vdx2 = __riscv_vfmul_vv_f64m1(vdx, vdx, vl);
            vfloat64m1_t vdy2 = __riscv_vfmul_vv_f64m1(vdy, vdy, vl);

            vxx = __riscv_vfadd_vv_f64m1(vxx, vdx2, vl);
            vyy = __riscv_vfadd_vv_f64m1(vyy, vdy2, vl);
            vxy = __riscv_vfadd_vv_f64m1(vxy, __riscv_vfmul_vv_f64m1(vdx, vdy, vl), vl);
            ven = __riscv_vfadd_vv_f64m1(ven, __riscv_vfadd_vv_f64m1(vdx2, vdy2, vl), vl);
        }

        vfloat64m1_t rxx = __riscv_vfredusum_vs_f64m1_f64m1(vxx, vzero, vl);
        vfloat64m1_t rxy = __riscv_vfredusum_vs_f64m1_f64m1(vxy, vzero, vl);
        vfloat64m1_t ryy = __riscv_vfredusum_vs_f64m1_f64m1(vyy, vzero, vl);
        vfloat64m1_t ren = __riscv_vfredusum_vs_f64m1_f64m1(ven, vzero, vl);

        double cov_xx = __riscv_vfmv_f_s_f64m1_f64(rxx);
        double cov_xy = __riscv_vfmv_f_s_f64m1_f64(rxy);
        double cov_yy = __riscv_vfmv_f_s_f64m1_f64(ryy);
        double energy = __riscv_vfmv_f_s_f64m1_f64(ren);

        for (; j < count; ++j) {
            const int idx = left + j;
            double dx = points[idx * 2] - mean_x;
            double dy = points[idx * 2 + 1] - mean_y;
            cov_xx += dx * dx;
            cov_xy += dx * dy;
            cov_yy += dy * dy;
            energy += dx * dx + dy * dy;
        }

        cov_xx /= (double)count;
        cov_xy /= (double)count;
        cov_yy /= (double)count;
        energy /= (double)count;

        int row = i * 6;
        X[row] = mean_x;
        X[row + 1] = mean_y;
        X[row + 2] = cov_xx;
        X[row + 3] = cov_xy;
        X[row + 4] = cov_yy;
        X[row + 5] = energy;

        global_energy += energy;
    }

    double avg_energy = global_energy / (double)n;

    for (int i = 0; i < n; ++i) {
        int row = i * 6;
        double anisotropy = X[row + 2] - X[row + 4];
        double cross = X[row + 3];

        int label = 0;
        if (X[row + 5] > avg_energy) {
            label = 1;
        }
        if (anisotropy * anisotropy < cross * cross) {
            label += 1;
        }
        Y[i] = label;
    }
}
