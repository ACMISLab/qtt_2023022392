/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4222
 * Dataset record id: teacher::codenet_a1e9749e95f83d43_variant_b::grounded_direct_v1
 * sample_id: codenet_a1e9749e95f83d43_variant_b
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
int matrix_prime_bucket_filter(const int *src, int rows, int cols, int src_stride,
                               int *dst, int dst_stride,
                               int bucket_count, int *bucket_hist, unsigned char *composite)
{
    if (!src || !dst || !bucket_hist || !composite) return 0;
    if (rows <= 0 || cols <= 0) return 0;
    if (src_stride < cols || dst_stride < cols) return 0;
    if (bucket_count <= 2) return 0;

    for (int k = 0; k < bucket_count; k++) {
        bucket_hist[k] = 0;
        composite[k] = 0;
    }

    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            int sum = 0;
            int cnt = 0;
            for (int di = -1; di <= 1; di++) {
                int r = i + di;
                if (r < 0 || r >= rows) continue;
                const int *row_ptr = src + r * src_stride;
                for (int dj = -1; dj <= 1; dj++) {
                    int c = j + dj;
                    if (c < 0 || c >= cols) continue;
                    sum += row_ptr[c];
                    cnt++;
                }
            }
            int norm = sum;
            if (norm < 0) norm = -norm;
            bucket_hist[norm % bucket_count] += cnt;
        }
    }

    composite[0] = 1;
    composite[1] = 1;
    for (int p = 2; p * p < bucket_count; p++) {
        if (composite[p]) continue;
        for (int m = p * p; m < bucket_count; m += p) {
            composite[m] = 1;
        }
    }

    int kept = 0;
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            int sum = 0;
            int cnt = 0;
            for (int di = -1; di <= 1; di++) {
                int r = i + di;
                if (r < 0 || r >= rows) continue;
                const int *row_ptr = src + r * src_stride;
                for (int dj = -1; dj <= 1; dj++) {
                    int c = j + dj;
                    if (c < 0 || c >= cols) continue;
                    sum += row_ptr[c];
                    cnt++;
                }
            }

            int norm = sum;
            if (norm < 0) norm = -norm;
            if (!composite[norm % bucket_count]) {
                dst[i * dst_stride + j] = sum / cnt;
                kept++;
            } else {
                dst[i * dst_stride + j] = src[i * src_stride + j];
            }
        }
    }

    return kept;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int matrix_prime_bucket_filter(const int *src, int rows, int cols, int src_stride, int *dst, int dst_stride, int bucket_count, int *bucket_hist, unsigned char *composite)
{
    if (!src || !dst || !bucket_hist || !composite) return 0;
    if (rows <= 0 || cols <= 0) return 0;
    if (src_stride < cols || dst_stride < cols) return 0;
    if (bucket_count <= 2) return 0;

    for (int k = 0; k < bucket_count; k++) {
        bucket_hist[k] = 0;
        composite[k] = 0;
    }

    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            int sum = 0;
            int cnt = 0;
            for (int di = -1; di <= 1; di++) {
                int r = i + di;
                if (r < 0 || r >= rows) continue;
                const int *row_ptr = src + r * src_stride;
                for (int dj = -1; dj <= 1; dj++) {
                    int c = j + dj;
                    if (c < 0 || c >= cols) continue;
                    sum += row_ptr[c];
                    cnt++;
                }
            }
            int norm = sum;
            if (norm < 0) norm = -norm;
            bucket_hist[norm % bucket_count] += cnt;
        }
    }

    composite[0] = 1;
    composite[1] = 1;
    for (int p = 2; p * p < bucket_count; p++) {
        if (composite[p]) continue;
        for (int m = p * p; m < bucket_count; m += p) {
            composite[m] = 1;
        }
    }

    int kept = 0;

    if (rows >= 3 && cols >= 3) {
        for (int i = 1; i < rows - 1; i++) {
            const int *row_m = src + (i - 1) * src_stride;
            const int *row_0 = src + i * src_stride;
            const int *row_p = src + (i + 1) * src_stride;
            int *dst_row = dst + i * dst_stride;
            const int *src_row = src + i * src_stride;
            size_t vlmax = __riscv_vsetvl_e32m1((size_t)(cols - 2));
            vint32m1_t vkept = __riscv_vmv_v_x_i32m1(0, vlmax);

            int j = 1;
            while (j < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - j));

                vint32m1_t s = __riscv_vle32_v_i32m1((const int32_t *)(row_m + j - 1), vl);
                s = __riscv_vadd_vv_i32m1(s, __riscv_vle32_v_i32m1((const int32_t *)(row_m + j), vl), vl);
                s = __riscv_vadd_vv_i32m1(s, __riscv_vle32_v_i32m1((const int32_t *)(row_m + j + 1), vl), vl);
                s = __riscv_vadd_vv_i32m1(s, __riscv_vle32_v_i32m1((const int32_t *)(row_0 + j - 1), vl), vl);
                s = __riscv_vadd_vv_i32m1(s, __riscv_vle32_v_i32m1((const int32_t *)(row_0 + j), vl), vl);
                s = __riscv_vadd_vv_i32m1(s, __riscv_vle32_v_i32m1((const int32_t *)(row_0 + j + 1), vl), vl);
                s = __riscv_vadd_vv_i32m1(s, __riscv_vle32_v_i32m1((const int32_t *)(row_p + j - 1), vl), vl);
                s = __riscv_vadd_vv_i32m1(s, __riscv_vle32_v_i32m1((const int32_t *)(row_p + j), vl), vl);
                s = __riscv_vadd_vv_i32m1(s, __riscv_vle32_v_i32m1((const int32_t *)(row_p + j + 1), vl), vl);

                vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(s, 0, vl);
                vint32m1_t sneg = __riscv_vrsub_vx_i32m1(s, 0, vl);
                vint32m1_t norm = __riscv_vmerge_vvm_i32m1(s, sneg, mneg, vl);
                vint32m1_t bidx = __riscv_vrem_vx_i32m1(norm, bucket_count, vl);
                vuint32m1_t bidx_u = __riscv_vreinterpret_v_i32m1_u32m1(bidx);

                vuint8mf4_t compv = __riscv_vluxei32_v_u8mf4((const uint8_t *)composite, bidx_u, vl);
                vbool32_t mkeep = __riscv_vmseq_vx_u8mf4_b32(compv, 0, vl);

                vint32m1_t avg = __riscv_vdiv_vx_i32m1(s, 9, vl);
                vint32m1_t center = __riscv_vle32_v_i32m1((const int32_t *)(src_row + j), vl);
                vint32m1_t out = __riscv_vmerge_vvm_i32m1(center, avg, mkeep, vl);
                __riscv_vse32_v_i32m1((int32_t *)(dst_row + j), out, vl);

                vint32m1_t v01 = __riscv_vmerge_vvm_i32m1(__riscv_vmv_v_x_i32m1(0, vl),
                                                          __riscv_vmv_v_x_i32m1(1, vl), mkeep, vl);
                vkept = __riscv_vadd_vv_i32m1(vkept, v01, vl);

                j += (int)vl;
            }

            (void)__riscv_vsetvl_e32m1(vlmax);
            vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vlmax);
            vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vkept, z, vlmax);
            kept += __riscv_vmv_x_s_i32m1_i32(red);
        }
    }

    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            if (rows >= 3 && cols >= 3 && i > 0 && i < rows - 1 && j > 0 && j < cols - 1) continue;
            int sum = 0;
            int cnt = 0;
            for (int di = -1; di <= 1; di++) {
                int r = i + di;
                if (r < 0 || r >= rows) continue;
                const int *row_ptr = src + r * src_stride;
                for (int dj = -1; dj <= 1; dj++) {
                    int c = j + dj;
                    if (c < 0 || c >= cols) continue;
                    sum += row_ptr[c];
                    cnt++;
                }
            }

            int norm = sum;
            if (norm < 0) norm = -norm;
            if (!composite[norm % bucket_count]) {
                dst[i * dst_stride + j] = sum / cnt;
                kept++;
            } else {
                dst[i * dst_stride + j] = src[i * src_stride + j];
            }
        }
    }

    return kept;
}
