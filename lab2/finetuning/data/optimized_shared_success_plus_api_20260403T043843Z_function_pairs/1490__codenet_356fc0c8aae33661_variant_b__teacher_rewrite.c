/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1490
 * Dataset record id: teacher::codenet_356fc0c8aae33661_variant_b::grounded_direct_v1
 * sample_id: codenet_356fc0c8aae33661_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int choose_block_and_filter(const int *src, int rows, int cols, int src_stride,
                            int block_h, int block_w,
                            int *dst, int dst_stride)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || src_stride < cols || dst_stride < cols ||
        block_h <= 0 || block_w <= 0 || block_h > rows || block_w > cols) {
        return -1;
    }

    int best_r = 0;
    int best_c = 0;
    long long best_score = 0x7fffffffffffffffLL;

    int r = 0;
    while (r + block_h <= rows) {
        int c = 0;
        while (c + block_w <= cols) {
            int i = 0;
            long long sum = 0;
            int first = src[r * src_stride + c];
            int local_min = first;
            int local_max = first;

            while (i < block_h) {
                int j = 0;
                int base = (r + i) * src_stride + c;
                while (j < block_w) {
                    int v = src[base + j];
                    sum += v;
                    if (v < local_min) local_min = v;
                    if (v > local_max) local_max = v;
                    j++;
                }
                i++;
            }

            long long spread = (long long)(local_max - local_min) * block_h * block_w;
            long long score = spread + sum;
            if (score < best_score) {
                best_score = score;
                best_r = r;
                best_c = c;
            }

            c += block_w;
        }
        r += block_h;
    }

    int i = 0;
    while (i < block_h) {
        int j = 0;
        while (j < block_w) {
            int rr = best_r + i;
            int cc = best_c + j;
            int dr = -1;
            int acc = 0;
            int cnt = 0;

            while (dr <= 1) {
                int dc = -1;
                while (dc <= 1) {
                    int nr = rr + dr;
                    int nc = cc + dc;
                    if (nr >= best_r && nr < best_r + block_h && nc >= best_c && nc < best_c + block_w) {
                        acc += src[nr * src_stride + nc];
                        cnt++;
                    }
                    dc++;
                }
                dr++;
            }

            dst[rr * dst_stride + cc] = acc / cnt;
            j++;
        }
        i++;
    }

    return best_r * cols + best_c;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int choose_block_and_filter(const int *src, int rows, int cols, int src_stride, int block_h, int block_w, int *dst, int dst_stride)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || src_stride < cols || dst_stride < cols ||
        block_h <= 0 || block_w <= 0 || block_h > rows || block_w > cols) {
        return -1;
    }

    const int32_t int_min = (int32_t)(-2147483647 - 1);
    const int32_t int_max = (int32_t)2147483647;
    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);

    int best_r = 0;
    int best_c = 0;
    long long best_score = 0x7fffffffffffffffLL;

    int r = 0;
    while (r + block_h <= rows) {
        int c = 0;
        while (c + block_w <= cols) {
            long long sum = 0;
            int local_min = (int)int_max;
            int local_max = (int)int_min;

            for (int i = 0; i < block_h; i++) {
                const int *rowp = src + (r + i) * src_stride + c;
                int j = 0;
                vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);
                vint32m1_t vmin = __riscv_vmv_v_x_i32m1(int_max, vlmax);
                vint32m1_t vmax = __riscv_vmv_v_x_i32m1(int_min, vlmax);
                while (j < block_w) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(block_w - j));
                    vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(rowp + j), vl);

                    vsum = __riscv_vadd_vv_i64m2(vsum, __riscv_vsext_vf2_i64m2(v, vl), vl);
                    vmin = __riscv_vmin_vv_i32m1(vmin, v, vl);
                    vmax = __riscv_vmax_vv_i32m1(vmax, v, vl);

                    j += (int)vl;
                }

                vint64m1_t vsum_init = __riscv_vmv_v_x_i64m1(0, vlmax);
                vint64m1_t vsum_red = __riscv_vredsum_vs_i64m2_i64m1(vsum, vsum_init, vlmax);
                sum += (long long)__riscv_vmv_x_s_i64m1_i64(vsum_red);

                vint32m1_t vmin_init = __riscv_vmv_v_x_i32m1(int_max, vlmax);
                vint32m1_t vmin_red = __riscv_vredmin_vs_i32m1_i32m1(vmin, vmin_init, vlmax);
                int row_min = (int)__riscv_vmv_x_s_i32m1_i32(vmin_red);
                if (row_min < local_min) {
                    local_min = row_min;
                }

                vint32m1_t vmax_init = __riscv_vmv_v_x_i32m1(int_min, vlmax);
                vint32m1_t vmax_red = __riscv_vredmax_vs_i32m1_i32m1(vmax, vmax_init, vlmax);
                int row_max = (int)__riscv_vmv_x_s_i32m1_i32(vmax_red);
                if (row_max > local_max) {
                    local_max = row_max;
                }
            }

            long long spread = (long long)(local_max - local_min) * (long long)block_h * (long long)block_w;
            long long score = spread + sum;
            if (score < best_score) {
                best_score = score;
                best_r = r;
                best_c = c;
            }

            c += block_w;
        }
        r += block_h;
    }

    for (int i = 0; i < block_h; i++) {
        for (int j = 0; j < block_w; j++) {
            int rr = best_r + i;
            int cc = best_c + j;
            int acc = 0;
            int cnt = 0;

            for (int dr = -1; dr <= 1; dr++) {
                for (int dc = -1; dc <= 1; dc++) {
                    int nr = rr + dr;
                    int nc = cc + dc;
                    if (nr >= best_r && nr < best_r + block_h && nc >= best_c && nc < best_c + block_w) {
                        acc += src[nr * src_stride + nc];
                        cnt++;
                    }
                }
            }

            dst[rr * dst_stride + cc] = acc / cnt;
        }
    }

    return best_r * cols + best_c;
}
