/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2673
 * Dataset record id: teacher::codenet_624859f0a2e0176d_variant_b::grounded_direct_v1
 * sample_id: codenet_624859f0a2e0176d_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: mat2d_int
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
int validate_and_score_partitioned_matrix(const int *matrix, int rows, int cols, unsigned int iter_mask, int *score_out) {
    if (matrix == 0 || score_out == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    long long score = 0;

    for (int r = 0; r < rows; ++r) {
        int left_seen = 0, right_seen = 0;
        int left_prev = 0, right_prev = 0;

        for (int c = 0; c < cols; ++c) {
            int v = matrix[r * cols + c];
            unsigned int bit = (iter_mask >> ((r + c) & 31)) & 1u;

            if (bit) {
                if (left_seen && v < left_prev) {
                    return 0;
                }
                left_prev = v;
                left_seen = 1;
            } else {
                if (right_seen && v < right_prev) {
                    return 0;
                }
                right_prev = v;
                right_seen = 1;
            }
        }
    }

    for (int r = 1; r + 1 < rows; ++r) {
        for (int c = 1; c + 1 < cols; ++c) {
            int idx = r * cols + c;
            long long lap = 4LL * matrix[idx]
                          - matrix[idx - 1]
                          - matrix[idx + 1]
                          - matrix[idx - cols]
                          - matrix[idx + cols];
            if (lap < 0) {
                lap = -lap;
            }
            score += lap;
        }
    }

    for (int r = 0; r + 1 < rows; r += 2) {
        for (int c = 0; c + 1 < cols; c += 2) {
            int base = r * cols + c;
            long long block_sum = (long long)matrix[base]
                                + matrix[base + 1]
                                + matrix[base + cols]
                                + matrix[base + cols + 1];
            score += block_sum;
        }
    }

    if (score > 2147483647LL) {
        score = 2147483647LL;
    } else if (score < -2147483647LL - 1LL) {
        score = -2147483647LL - 1LL;
    }

    *score_out = (int)score;
    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int validate_and_score_partitioned_matrix(const int *matrix, int rows, int cols, unsigned int iter_mask, int *score_out)
{
    if (matrix == 0 || score_out == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        int left_seen = 0, right_seen = 0;
        int left_prev = 0, right_prev = 0;

        for (int c = 0; c < cols; ++c) {
            int v = matrix[r * cols + c];
            unsigned int bit = (iter_mask >> ((r + c) & 31)) & 1u;

            if (bit) {
                if (left_seen && v < left_prev) {
                    return 0;
                }
                left_prev = v;
                left_seen = 1;
            } else {
                if (right_seen && v < right_prev) {
                    return 0;
                }
                right_prev = v;
                right_seen = 1;
            }
        }
    }

    const size_t vlmax = __riscv_vsetvlmax_e64m2();
    vint64m2_t vsum_acc = __riscv_vmv_v_x_i64m2(0, vlmax);

    if (rows > 2 && cols > 2) {
        for (int r = 1; r + 1 < rows; ++r) {
            const int32_t *row = (const int32_t *)(matrix + (ptrdiff_t)r * cols);
            const int32_t *row_up = row - cols;
            const int32_t *row_down = row + cols;

            for (int c = 1; c < cols - 1; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

                vint32m1_t v_center = __riscv_vle32_v_i32m1(row + c, vl);
                vint32m1_t v_left   = __riscv_vle32_v_i32m1(row + c - 1, vl);
                vint32m1_t v_right  = __riscv_vle32_v_i32m1(row + c + 1, vl);
                vint32m1_t v_up     = __riscv_vle32_v_i32m1(row_up + c, vl);
                vint32m1_t v_down   = __riscv_vle32_v_i32m1(row_down + c, vl);

                vint64m2_t lap = __riscv_vmul_vx_i64m2(__riscv_vwadd_vx_i64m2(v_center, 0, vl), 4, vl);
                lap = __riscv_vsub_vv_i64m2(lap, __riscv_vwadd_vx_i64m2(v_left, 0, vl), vl);
                lap = __riscv_vsub_vv_i64m2(lap, __riscv_vwadd_vx_i64m2(v_right, 0, vl), vl);
                lap = __riscv_vsub_vv_i64m2(lap, __riscv_vwadd_vx_i64m2(v_up, 0, vl), vl);
                lap = __riscv_vsub_vv_i64m2(lap, __riscv_vwadd_vx_i64m2(v_down, 0, vl), vl);

                vint64m2_t vabs = __riscv_vmax_vv_i64m2(lap, __riscv_vneg_v_i64m2(lap, vl), vl);
                vsum_acc = __riscv_vadd_vv_i64m2(vsum_acc, vabs, vl);

                c += (int)vl;
            }
        }
    }

    if (rows > 1 && cols > 1) {
        const int blocks = cols / 2;
        const ptrdiff_t col_stride = (ptrdiff_t)2 * (ptrdiff_t)sizeof(int);

        for (int r = 0; r + 1 < rows; r += 2) {
            const int32_t *row0 = (const int32_t *)(matrix + (ptrdiff_t)r * cols);
            const int32_t *row1 = row0 + cols;

            for (int b = 0; b < blocks; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(blocks - b));
                const int32_t *p0 = row0 + 2 * (ptrdiff_t)b;
                const int32_t *p1 = row1 + 2 * (ptrdiff_t)b;

                vint32m1_t r0e = __riscv_vlse32_v_i32m1(p0, col_stride, vl);
                vint32m1_t r0o = __riscv_vlse32_v_i32m1(p0 + 1, col_stride, vl);
                vint32m1_t r1e = __riscv_vlse32_v_i32m1(p1, col_stride, vl);
                vint32m1_t r1o = __riscv_vlse32_v_i32m1(p1 + 1, col_stride, vl);

                vint64m2_t sum64 = __riscv_vwadd_vx_i64m2(r0e, 0, vl);
                sum64 = __riscv_vadd_vv_i64m2(sum64, __riscv_vwadd_vx_i64m2(r0o, 0, vl), vl);
                sum64 = __riscv_vadd_vv_i64m2(sum64, __riscv_vwadd_vx_i64m2(r1e, 0, vl), vl);
                sum64 = __riscv_vadd_vv_i64m2(sum64, __riscv_vwadd_vx_i64m2(r1o, 0, vl), vl);
                vsum_acc = __riscv_vadd_vv_i64m2(vsum_acc, sum64, vl);

                b += (int)vl;
            }
        }
    }

    vint64m1_t vinit = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vsum_acc, vinit, vlmax);
    long long score = (long long)__riscv_vmv_x_s_i64m1_i64(vred);

    if (score > 2147483647LL) {
        score = 2147483647LL;
    } else if (score < -2147483647LL - 1LL) {
        score = -2147483647LL - 1LL;
    }

    *score_out = (int)score;
    return 1;
}
