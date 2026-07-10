/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6733
 * Dataset record id: teacher::codenet_370d087bb49e3dc2_variant_b::grounded_direct_v1
 * sample_id: codenet_370d087bb49e3dc2_variant_b
 * split: val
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
int build_block_neighborhood_profile(const int *matrix, int rows, int cols, int block_h, int block_w, long *profile) {
    if (!matrix || !profile || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    int block_rows = rows / block_h;
    int block_cols = cols / block_w;
    if (block_rows <= 0 || block_cols <= 0) {
        return 0;
    }

    int success = 1;

    for (int br = 0; br < block_rows; ++br) {
        for (int bc = 0; bc < block_cols; ++bc) {
            int r0 = br * block_h;
            int c0 = bc * block_w;
            long sum = 0;

            for (int r = r0; r < r0 + block_h; ++r) {
                for (int c = c0; c < c0 + block_w; ++c) {
                    long v = matrix[r * cols + c];
                    if (r > 0) v += matrix[(r - 1) * cols + c];
                    if (r + 1 < rows) v += matrix[(r + 1) * cols + c];
                    if (c > 0) v += matrix[r * cols + (c - 1)];
                    if (c + 1 < cols) v += matrix[r * cols + (c + 1)];
                    sum += v;
                }
            }

            profile[br * block_cols + bc] = sum;
        }

        for (int bc = 0; bc < block_cols - 1; ++bc) {
            long left = profile[br * block_cols + bc];
            long right = profile[br * block_cols + bc + 1];
            if (left >= right) {
                success = 0;
                break;
            }
        }

        if (!success) {
            break;
        }
    }

    return success;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_block_neighborhood_profile(const int *matrix, int rows, int cols, int block_h, int block_w, long *profile)
{
    if (!matrix || !profile || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    int block_rows = rows / block_h;
    int block_cols = cols / block_w;
    if (block_rows <= 0 || block_cols <= 0) {
        return 0;
    }

    int success = 1;
    const int32_t *m32 = (const int32_t *)matrix;

    for (int br = 0; br < block_rows; ++br) {
        for (int bc = 0; bc < block_cols; ++bc) {
            int r0 = br * block_h;
            int c0 = bc * block_w;
            int r1 = r0 + block_h;
            int c1 = c0 + block_w;
            long sum = 0;

            for (int r = r0; r < r1; ++r) {
                const int32_t *row = m32 + (size_t)r * (size_t)cols;
                const int32_t *up =
                    (r > 0) ? (m32 + (size_t)(r - 1) * (size_t)cols) : 0;
                const int32_t *dn =
                    (r + 1 < rows) ? (m32 + (size_t)(r + 1) * (size_t)cols) : 0;

                int vec_start = c0;
                int vec_end = c1;

                if (vec_start == 0) {
                    long v = row[0];
                    if (up) v += up[0];
                    if (dn) v += dn[0];
                    if (cols > 1) v += row[1];
                    sum += v;
                    vec_start = 1;
                }
                if (vec_end == cols) {
                    vec_end = cols - 1;
                }

                if (vec_start < vec_end) {
                    int span = vec_end - vec_start;
                    size_t vl = __riscv_vsetvl_e32m1((size_t)span);
                    vint64m2_t vsum = __riscv_vmv_v_x_i64m2((int64_t)0, vl);

                    int c = vec_start;
                    for (; c + (int)vl <= vec_end; c += (int)vl) {
                        const int32_t *base = row + c;

                        vint32m1_t vacc = __riscv_vle32_v_i32m1(base, vl);
                        if (up) {
                            vacc = __riscv_vadd_vv_i32m1(
                                vacc, __riscv_vle32_v_i32m1(up + c, vl), vl);
                        }
                        if (dn) {
                            vacc = __riscv_vadd_vv_i32m1(
                                vacc, __riscv_vle32_v_i32m1(dn + c, vl), vl);
                        }

                        vacc = __riscv_vadd_vv_i32m1(
                            vacc, __riscv_vle32_v_i32m1(base - 1, vl), vl);
                        vacc = __riscv_vadd_vv_i32m1(
                            vacc, __riscv_vle32_v_i32m1(base + 1, vl), vl);

                        vsum = __riscv_vadd_vv_i64m2(vsum,
                                                     __riscv_vwadd_vx_i64m2(vacc, 0, vl),
                                                     vl);
                    }

                    vint64m1_t vzero = __riscv_vmv_v_x_i64m1((int64_t)0, (size_t)1);
                    vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vsum, vzero, vl);
                    int64_t out = 0;
                    __riscv_vse64_v_i64m1(&out, red, (size_t)1);
                    sum += (long)out;

                    for (; c < vec_end; ++c) {
                        long v = row[c];
                        if (up) v += up[c];
                        if (dn) v += dn[c];
                        v += row[c - 1];
                        v += row[c + 1];
                        sum += v;
                    }
                }

                if (c1 == cols && cols > 1) {
                    int cc = cols - 1;
                    long v = row[cc];
                    if (up) v += up[cc];
                    if (dn) v += dn[cc];
                    v += row[cc - 1];
                    sum += v;
                }
            }

            profile[br * block_cols + bc] = sum;
        }

        for (int bc = 0; bc < block_cols - 1; ++bc) {
            long left = profile[br * block_cols + bc];
            long right = profile[br * block_cols + bc + 1];
            if (left >= right) {
                success = 0;
                break;
            }
        }

        if (!success) {
            break;
        }
    }

    return success;
}
