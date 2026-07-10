/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6952
 * Dataset record id: teacher::codenet_8c4775707c7496e2_variant_b::grounded_direct_v1
 * sample_id: codenet_8c4775707c7496e2_variant_b
 * split: val
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
void tiled_neighbor_accumulate(const double *src, int rows, int cols, int src_stride,
                               double *dst, int dst_stride, int k)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || src_stride < cols || dst_stride < cols) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            dst[r * dst_stride + c] = src[r * src_stride + c];
        }
    }

    if (rows < 3 || cols < 3) {
        return;
    }

    double kd = (k > 0) ? (double)k : 1.0;

    for (int br = 1; br < rows - 1; br += 4) {
        int r_end = br + 4;
        if (r_end > rows - 1) {
            r_end = rows - 1;
        }

        for (int bc = 1; bc < cols - 1; bc += 4) {
            int c_end = bc + 4;
            if (c_end > cols - 1) {
                c_end = cols - 1;
            }

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    double sum =
                        src[(r - 1) * src_stride + (c - 1)] +
                        src[(r - 1) * src_stride + c] +
                        src[(r - 1) * src_stride + (c + 1)] +
                        src[r * src_stride + (c - 1)] +
                        src[r * src_stride + c] +
                        src[r * src_stride + (c + 1)] +
                        src[(r + 1) * src_stride + (c - 1)] +
                        src[(r + 1) * src_stride + c] +
                        src[(r + 1) * src_stride + (c + 1)];

                    int phase = 0;
                    if (k > 0) {
                        int linear = r * cols + c;
                        phase = (3 * (r + 1) + 7 * c + 9 * linear) % k;
                    }

                    dst[r * dst_stride + c] = sum / 9.0 + (double)phase / kd;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void tiled_neighbor_accumulate(const double *src, int rows, int cols, int src_stride, double *dst, int dst_stride, int k)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || src_stride < cols || dst_stride < cols) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        const double *srow = src + r * src_stride;
        double *drow = dst + r * dst_stride;
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(cols - c));
            vfloat64m1_t v = __riscv_vle64_v_f64m1(srow + c, vl);
            __riscv_vse64_v_f64m1(drow + c, v, vl);
            c += (int)vl;
        }
    }

    if (rows < 3 || cols < 3) {
        return;
    }

    const double inv9 = 1.0 / 9.0;
    const int kpos = (k > 0);
    const double inv_kd = kpos ? (1.0 / (double)k) : 0.0;

    const int c_end = cols - 1;
    for (int r = 1; r < rows - 1; ++r) {
        const double *row_m1 = src + (r - 1) * src_stride;
        const double *row_0 = src + r * src_stride;
        const double *row_p1 = src + (r + 1) * src_stride;
        double *drow = dst + r * dst_stride;

        const uint64_t A = (uint64_t)(3 * (r + 1)) + (uint64_t)(9 * (int64_t)r * (int64_t)cols);

        int c = 1;
        while (c < c_end) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(c_end - c));

            vfloat64m1_t s00 = __riscv_vle64_v_f64m1(row_m1 + (c - 1), vl);
            vfloat64m1_t s01 = __riscv_vle64_v_f64m1(row_m1 + c, vl);
            vfloat64m1_t s02 = __riscv_vle64_v_f64m1(row_m1 + (c + 1), vl);

            vfloat64m1_t s10 = __riscv_vle64_v_f64m1(row_0 + (c - 1), vl);
            vfloat64m1_t s11 = __riscv_vle64_v_f64m1(row_0 + c, vl);
            vfloat64m1_t s12 = __riscv_vle64_v_f64m1(row_0 + (c + 1), vl);

            vfloat64m1_t s20 = __riscv_vle64_v_f64m1(row_p1 + (c - 1), vl);
            vfloat64m1_t s21 = __riscv_vle64_v_f64m1(row_p1 + c, vl);
            vfloat64m1_t s22 = __riscv_vle64_v_f64m1(row_p1 + (c + 1), vl);

            vfloat64m1_t sum = __riscv_vfadd_vv_f64m1(s00, s01, vl);
            sum = __riscv_vfadd_vv_f64m1(sum, s02, vl);
            sum = __riscv_vfadd_vv_f64m1(sum, s10, vl);
            sum = __riscv_vfadd_vv_f64m1(sum, s11, vl);
            sum = __riscv_vfadd_vv_f64m1(sum, s12, vl);
            sum = __riscv_vfadd_vv_f64m1(sum, s20, vl);
            sum = __riscv_vfadd_vv_f64m1(sum, s21, vl);
            sum = __riscv_vfadd_vv_f64m1(sum, s22, vl);
            sum = __riscv_vfmul_vf_f64m1(sum, inv9, vl);

            if (kpos) {
                vuint64m1_t vid = __riscv_vid_v_u64m1(vl);
                vuint64m1_t cidx = __riscv_vadd_vx_u64m1(vid, (uint64_t)c, vl);
                vuint64m1_t phase = __riscv_vmul_vx_u64m1(cidx, 16, vl);
                phase = __riscv_vadd_vx_u64m1(phase, A, vl);
                phase = __riscv_vremu_vx_u64m1(phase, (uint64_t)k, vl);
                vfloat64m1_t phase_d = __riscv_vfcvt_f_xu_v_f64m1(phase, vl);
                phase_d = __riscv_vfmul_vf_f64m1(phase_d, inv_kd, vl);
                sum = __riscv_vfadd_vv_f64m1(sum, phase_d, vl);
            }

            __riscv_vse64_v_f64m1(drow + c, sum, vl);
            c += (int)vl;
        }
    }
}
