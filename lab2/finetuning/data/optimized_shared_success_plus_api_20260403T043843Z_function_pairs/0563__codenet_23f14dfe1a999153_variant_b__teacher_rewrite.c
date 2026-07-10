/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0563
 * Dataset record id: teacher::codenet_23f14dfe1a999153_variant_b::grounded_direct_v1
 * sample_id: codenet_23f14dfe1a999153_variant_b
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
void prime_guided_block_filter(const float *src, float *dst, int rows, int cols, unsigned char *prime_mask) {
    if (!src || !dst || !prime_mask || rows <= 0 || cols <= 0) {
        return;
    }

    long long total_ll = (long long)rows * (long long)cols;
    if (total_ll > 2147483647LL) {
        return;
    }
    int total = (int)total_ll;

    for (int i = 0; i < total; ++i) {
        prime_mask[i] = 1;
    }
    if (total > 0) prime_mask[0] = 0;
    if (total > 1) prime_mask[1] = 0;

    for (int i = 2; (long long)i * (long long)i < (long long)total; ++i) {
        if (prime_mask[i]) {
            for (int j = i + i; j < total; j += i) {
                prime_mask[j] = 0;
            }
        }
    }

    const int block = 8;
    for (int br = 0; br < rows; br += block) {
        int r_end = br + block;
        if (r_end > rows) r_end = rows;

        for (int bc = 0; bc < cols; bc += block) {
            int c_end = bc + block;
            if (c_end > cols) c_end = cols;

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int idx = r * cols + c;
                    float sum = 0.0f;
                    float wsum = 0.0f;

                    for (int dr = -1; dr <= 1; ++dr) {
                        int nr = r + dr;
                        if (nr < 0 || nr >= rows) continue;
                        int row_base = nr * cols;

                        for (int dc = -1; dc <= 1; ++dc) {
                            int nc = c + dc;
                            if (nc < 0 || nc >= cols) continue;

                            int nidx = row_base + nc;
                            float w = prime_mask[nidx] ? 1.0f : 0.4f;
                            sum += src[nidx] * w;
                            wsum += w;
                        }
                    }

                    dst[idx] = (wsum > 0.0f) ? (sum / wsum) : src[idx];
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void prime_guided_block_filter(const float *src, float *dst, int rows, int cols, unsigned char *prime_mask)
{
    if (!src || !dst || !prime_mask || rows <= 0 || cols <= 0) {
        return;
    }

    long long total_ll = (long long)rows * (long long)cols;
    if (total_ll > 2147483647LL) {
        return;
    }
    int total = (int)total_ll;

    for (int i = 0; i < total; ++i) {
        prime_mask[i] = 1;
    }
    if (total > 0) prime_mask[0] = 0;
    if (total > 1) prime_mask[1] = 0;

    for (int i = 2; (long long)i * (long long)i < (long long)total; ++i) {
        if (prime_mask[i]) {
            for (int j = i + i; j < total; j += i) {
                prime_mask[j] = 0;
            }
        }
    }

    if (rows < 3 || cols < 3) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                int idx = r * cols + c;
                float sum = 0.0f;
                float wsum = 0.0f;
                for (int dr = -1; dr <= 1; ++dr) {
                    int nr = r + dr;
                    if (nr < 0 || nr >= rows) continue;
                    int row_base = nr * cols;
                    for (int dc = -1; dc <= 1; ++dc) {
                        int nc = c + dc;
                        if (nc < 0 || nc >= cols) continue;
                        int nidx = row_base + nc;
                        float w = prime_mask[nidx] ? 1.0f : 0.4f;
                        sum += src[nidx] * w;
                        wsum += w;
                    }
                }
                dst[idx] = (wsum > 0.0f) ? (sum / wsum) : src[idx];
            }
        }
        return;
    }

    const float w_base = 0.4f;
    const float w_extra = 0.6f;
    const float interior_wsum_base = 3.6f;

    for (int r = 1; r < rows - 1; ++r) {
        int row_base = r * cols;
        int c = 1;
        while (c < cols - 1) {
            size_t remaining = (size_t)((cols - 1) - c);
            size_t vl = __riscv_vsetvl_e32m4(remaining);

            const float *row0 = src + (r - 1) * cols + c;
            const float *row1 = src + r * cols + c;
            const float *row2 = src + (r + 1) * cols + c;

            const unsigned char *pm0 = prime_mask + (r - 1) * cols + c;
            const unsigned char *pm1 = prime_mask + r * cols + c;
            const unsigned char *pm2 = prime_mask + (r + 1) * cols + c;

            vfloat32m4_t v00 = __riscv_vle32_v_f32m4(row0 - 1, vl);
            vfloat32m4_t v01 = __riscv_vle32_v_f32m4(row0, vl);
            vfloat32m4_t v02 = __riscv_vle32_v_f32m4(row0 + 1, vl);
            vfloat32m4_t v10 = __riscv_vle32_v_f32m4(row1 - 1, vl);
            vfloat32m4_t v11 = __riscv_vle32_v_f32m4(row1, vl);
            vfloat32m4_t v12 = __riscv_vle32_v_f32m4(row1 + 1, vl);
            vfloat32m4_t v20 = __riscv_vle32_v_f32m4(row2 - 1, vl);
            vfloat32m4_t v21 = __riscv_vle32_v_f32m4(row2, vl);
            vfloat32m4_t v22 = __riscv_vle32_v_f32m4(row2 + 1, vl);

            vfloat32m4_t v_sum = __riscv_vfmul_vf_f32m4(v00, w_base, vl);
            v_sum = __riscv_vfmacc_vf_f32m4(v_sum, w_base, v01, vl);
            v_sum = __riscv_vfmacc_vf_f32m4(v_sum, w_base, v02, vl);

            v_sum = __riscv_vfmacc_vf_f32m4(v_sum, w_base, v10, vl);
            v_sum = __riscv_vfmacc_vf_f32m4(v_sum, w_base, v11, vl);
            v_sum = __riscv_vfmacc_vf_f32m4(v_sum, w_base, v12, vl);

            v_sum = __riscv_vfmacc_vf_f32m4(v_sum, w_base, v20, vl);
            v_sum = __riscv_vfmacc_vf_f32m4(v_sum, w_base, v21, vl);
            v_sum = __riscv_vfmacc_vf_f32m4(v_sum, w_base, v22, vl);

            vfloat32m4_t v_wsum = __riscv_vfmv_v_f_f32m4(interior_wsum_base, vl);
            vfloat32m4_t v_zero = __riscv_vfmv_v_f_f32m4(0.0f, vl);
            vfloat32m4_t v_wextra = __riscv_vfmv_v_f_f32m4(w_extra, vl);

            vbool8_t m00 = __riscv_vmsne_vx_u8m1_b8(__riscv_vle8_v_u8m1(pm0 - 1, vl), 0, vl);
            v_sum = __riscv_vfmacc_vf_f32m4(v_sum, w_extra, __riscv_vmerge_vvm_f32m4(v_zero, v00, m00, vl), vl);
            v_wsum = __riscv_vfadd_vv_f32m4(v_wsum, __riscv_vmerge_vvm_f32m4(v_zero, v_wextra, m00, vl), vl);

            vbool8_t m01 = __riscv_vmsne_vx_u8m1_b8(__riscv_vle8_v_u8m1(pm0, vl), 0, vl);
            v_sum = __riscv_vfmacc_vf_f32m4(v_sum, w_extra, __riscv_vmerge_vvm_f32m4(v_zero, v01, m01, vl), vl);
            v_wsum = __riscv_vfadd_vv_f32m4(v_wsum, __riscv_vmerge_vvm_f32m4(v_zero, v_wextra, m01, vl), vl);

            vbool8_t m02 = __riscv_vmsne_vx_u8m1_b8(__riscv_vle8_v_u8m1(pm0 + 1, vl), 0, vl);
            v_sum = __riscv_vfmacc_vf_f32m4(v_sum, w_extra, __riscv_vmerge_vvm_f32m4(v_zero, v02, m02, vl), vl);
            v_wsum = __riscv_vfadd_vv_f32m4(v_wsum, __riscv_vmerge_vvm_f32m4(v_zero, v_wextra, m02, vl), vl);

            vbool8_t m10 = __riscv_vmsne_vx_u8m1_b8(__riscv_vle8_v_u8m1(pm1 - 1, vl), 0, vl);
            v_sum = __riscv_vfmacc_vf_f32m4(v_sum, w_extra, __riscv_vmerge_vvm_f32m4(v_zero, v10, m10, vl), vl);
            v_wsum = __riscv_vfadd_vv_f32m4(v_wsum, __riscv_vmerge_vvm_f32m4(v_zero, v_wextra, m10, vl), vl);

            vbool8_t m11 = __riscv_vmsne_vx_u8m1_b8(__riscv_vle8_v_u8m1(pm1, vl), 0, vl);
            v_sum = __riscv_vfmacc_vf_f32m4(v_sum, w_extra, __riscv_vmerge_vvm_f32m4(v_zero, v11, m11, vl), vl);
            v_wsum = __riscv_vfadd_vv_f32m4(v_wsum, __riscv_vmerge_vvm_f32m4(v_zero, v_wextra, m11, vl), vl);

            vbool8_t m12 = __riscv_vmsne_vx_u8m1_b8(__riscv_vle8_v_u8m1(pm1 + 1, vl), 0, vl);
            v_sum = __riscv_vfmacc_vf_f32m4(v_sum, w_extra, __riscv_vmerge_vvm_f32m4(v_zero, v12, m12, vl), vl);
            v_wsum = __riscv_vfadd_vv_f32m4(v_wsum, __riscv_vmerge_vvm_f32m4(v_zero, v_wextra, m12, vl), vl);

            vbool8_t m20 = __riscv_vmsne_vx_u8m1_b8(__riscv_vle8_v_u8m1(pm2 - 1, vl), 0, vl);
            v_sum = __riscv_vfmacc_vf_f32m4(v_sum, w_extra, __riscv_vmerge_vvm_f32m4(v_zero, v20, m20, vl), vl);
            v_wsum = __riscv_vfadd_vv_f32m4(v_wsum, __riscv_vmerge_vvm_f32m4(v_zero, v_wextra, m20, vl), vl);

            vbool8_t m21 = __riscv_vmsne_vx_u8m1_b8(__riscv_vle8_v_u8m1(pm2, vl), 0, vl);
            v_sum = __riscv_vfmacc_vf_f32m4(v_sum, w_extra, __riscv_vmerge_vvm_f32m4(v_zero, v21, m21, vl), vl);
            v_wsum = __riscv_vfadd_vv_f32m4(v_wsum, __riscv_vmerge_vvm_f32m4(v_zero, v_wextra, m21, vl), vl);

            vbool8_t m22 = __riscv_vmsne_vx_u8m1_b8(__riscv_vle8_v_u8m1(pm2 + 1, vl), 0, vl);
            v_sum = __riscv_vfmacc_vf_f32m4(v_sum, w_extra, __riscv_vmerge_vvm_f32m4(v_zero, v22, m22, vl), vl);
            v_wsum = __riscv_vfadd_vv_f32m4(v_wsum, __riscv_vmerge_vvm_f32m4(v_zero, v_wextra, m22, vl), vl);

            vfloat32m4_t v_out = __riscv_vfdiv_vv_f32m4(v_sum, v_wsum, vl);
            __riscv_vse32_v_f32m4(dst + row_base + c, v_out, vl);

            c += (int)vl;
        }
    }

    {
        int r = 0;
        int row_base = r * cols;
        for (int c = 0; c < cols; ++c) {
            int idx = row_base + c;
            float sum = 0.0f;
            float wsum = 0.0f;
            for (int dr = -1; dr <= 1; ++dr) {
                int nr = r + dr;
                if (nr < 0 || nr >= rows) continue;
                int nrow_base = nr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int nc = c + dc;
                    if (nc < 0 || nc >= cols) continue;
                    int nidx = nrow_base + nc;
                    float w = prime_mask[nidx] ? 1.0f : 0.4f;
                    sum += src[nidx] * w;
                    wsum += w;
                }
            }
            dst[idx] = (wsum > 0.0f) ? (sum / wsum) : src[idx];
        }
    }

    {
        int r = rows - 1;
        int row_base = r * cols;
        for (int c = 0; c < cols; ++c) {
            int idx = row_base + c;
            float sum = 0.0f;
            float wsum = 0.0f;
            for (int dr = -1; dr <= 1; ++dr) {
                int nr = r + dr;
                if (nr < 0 || nr >= rows) continue;
                int nrow_base = nr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int nc = c + dc;
                    if (nc < 0 || nc >= cols) continue;
                    int nidx = nrow_base + nc;
                    float w = prime_mask[nidx] ? 1.0f : 0.4f;
                    sum += src[nidx] * w;
                    wsum += w;
                }
            }
            dst[idx] = (wsum > 0.0f) ? (sum / wsum) : src[idx];
        }
    }

    for (int r = 1; r < rows - 1; ++r) {
        int c = 0;
        int idx = r * cols + c;
        float sum = 0.0f;
        float wsum = 0.0f;
        for (int dr = -1; dr <= 1; ++dr) {
            int nr = r + dr;
            if (nr < 0 || nr >= rows) continue;
            int nrow_base = nr * cols;
            for (int dc = -1; dc <= 1; ++dc) {
                int nc = c + dc;
                if (nc < 0 || nc >= cols) continue;
                int nidx = nrow_base + nc;
                float w = prime_mask[nidx] ? 1.0f : 0.4f;
                sum += src[nidx] * w;
                wsum += w;
            }
        }
        dst[idx] = (wsum > 0.0f) ? (sum / wsum) : src[idx];

        c = cols - 1;
        idx = r * cols + c;
        sum = 0.0f;
        wsum = 0.0f;
        for (int dr = -1; dr <= 1; ++dr) {
            int nr = r + dr;
            if (nr < 0 || nr >= rows) continue;
            int nrow_base = nr * cols;
            for (int dc = -1; dc <= 1; ++dc) {
                int nc = c + dc;
                if (nc < 0 || nc >= cols) continue;
                int nidx = nrow_base + nc;
                float w = prime_mask[nidx] ? 1.0f : 0.4f;
                sum += src[nidx] * w;
                wsum += w;
            }
        }
        dst[idx] = (wsum > 0.0f) ? (sum / wsum) : src[idx];
    }
}
