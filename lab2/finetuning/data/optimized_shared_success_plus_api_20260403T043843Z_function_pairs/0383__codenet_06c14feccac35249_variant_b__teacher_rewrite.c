/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0383
 * Dataset record id: teacher::codenet_06c14feccac35249_variant_b::grounded_direct_v1
 * sample_id: codenet_06c14feccac35249_variant_b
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
long accumulate_weighted_neighborhood(const int *src, int rows, int cols, long *dst) {
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return 0;
    }

    long total = 0;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            long acc = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int nr = r + dr;
                if (nr < 0 || nr >= rows) {
                    continue;
                }
                for (int dc = -1; dc <= 1; ++dc) {
                    int nc = c + dc;
                    if (nc < 0 || nc >= cols) {
                        continue;
                    }

                    int dist = (dr < 0 ? -dr : dr) + (dc < 0 ? -dc : dc);
                    int level = 3 - dist;
                    long weight = 1;
                    for (int k = level; k > 0; --k) {
                        weight *= k;
                    }

                    acc += (long)src[nr * cols + nc] * weight;
                }
            }
            dst[r * cols + c] = acc;
            total += acc;
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long accumulate_weighted_neighborhood(const int *src, int rows, int cols, long *dst)
{
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return 0;
    }

    long total = 0;

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            if (r > 0 && r < rows - 1 && c > 0 && c < cols - 1) {
                continue;
            }

            long acc = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int nr = r + dr;
                if (nr < 0 || nr >= rows) {
                    continue;
                }
                for (int dc = -1; dc <= 1; ++dc) {
                    int nc = c + dc;
                    if (nc < 0 || nc >= cols) {
                        continue;
                    }

                    int abs_dr = dr < 0 ? -dr : dr;
                    int abs_dc = dc < 0 ? -dc : dc;
                    int dist = abs_dr + abs_dc;
                    long weight = (dist == 0) ? 6L : (dist == 1) ? 2L : 1L;

                    acc += (long)src[nr * cols + nc] * weight;
                }
            }

            dst[r * cols + c] = acc;
            total += acc;
        }
    }

    if (rows > 2 && cols > 2) {
        const int32_t *src32 = (const int32_t *)src;
        int64_t *dst64 = (int64_t *)(void *)dst;

        for (int r = 1; r < rows - 1; ++r) {
            const int32_t *up = src32 + (r - 1) * cols;
            const int32_t *mid = src32 + r * cols;
            const int32_t *down = src32 + (r + 1) * cols;
            int64_t *out = dst64 + (ptrdiff_t)r * cols;

            for (int c = 1; c < cols - 1; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

                vint32m1_t up_l = __riscv_vle32_v_i32m1(up + c - 1, vl);
                vint32m1_t up_m = __riscv_vle32_v_i32m1(up + c, vl);
                vint32m1_t up_r = __riscv_vle32_v_i32m1(up + c + 1, vl);
                vint32m1_t mid_l = __riscv_vle32_v_i32m1(mid + c - 1, vl);
                vint32m1_t mid_m = __riscv_vle32_v_i32m1(mid + c, vl);
                vint32m1_t mid_r = __riscv_vle32_v_i32m1(mid + c + 1, vl);
                vint32m1_t down_l = __riscv_vle32_v_i32m1(down + c - 1, vl);
                vint32m1_t down_m = __riscv_vle32_v_i32m1(down + c, vl);
                vint32m1_t down_r = __riscv_vle32_v_i32m1(down + c + 1, vl);

                vint64m2_t acc = __riscv_vsext_vf2_i64m2(up_l, vl);
                vint64m2_t tmp = __riscv_vsext_vf2_i64m2(up_m, vl);
                acc = __riscv_vadd_vv_i64m2(acc, __riscv_vmul_vx_i64m2(tmp, 2, vl), vl);
                acc = __riscv_vadd_vv_i64m2(acc, __riscv_vsext_vf2_i64m2(up_r, vl), vl);

                tmp = __riscv_vsext_vf2_i64m2(mid_l, vl);
                acc = __riscv_vadd_vv_i64m2(acc, __riscv_vmul_vx_i64m2(tmp, 2, vl), vl);
                tmp = __riscv_vsext_vf2_i64m2(mid_m, vl);
                acc = __riscv_vadd_vv_i64m2(acc, __riscv_vmul_vx_i64m2(tmp, 6, vl), vl);
                tmp = __riscv_vsext_vf2_i64m2(mid_r, vl);
                acc = __riscv_vadd_vv_i64m2(acc, __riscv_vmul_vx_i64m2(tmp, 2, vl), vl);

                acc = __riscv_vadd_vv_i64m2(acc, __riscv_vsext_vf2_i64m2(down_l, vl), vl);
                tmp = __riscv_vsext_vf2_i64m2(down_m, vl);
                acc = __riscv_vadd_vv_i64m2(acc, __riscv_vmul_vx_i64m2(tmp, 2, vl), vl);
                acc = __riscv_vadd_vv_i64m2(acc, __riscv_vsext_vf2_i64m2(down_r, vl), vl);

                __riscv_vse64_v_i64m2(out + c, acc, vl);

                vint64m1_t vchunk = __riscv_vmv_v_x_i64m1(0, 1);
                vchunk = __riscv_vredsum_vs_i64m2_i64m1(acc, vchunk, vl);
                total += (long)__riscv_vmv_x_s_i64m1_i64(vchunk);

                c += (int)vl;
            }
        }
    }

    return total;
}
