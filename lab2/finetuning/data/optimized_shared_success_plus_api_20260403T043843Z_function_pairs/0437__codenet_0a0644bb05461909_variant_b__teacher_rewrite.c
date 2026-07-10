/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0437
 * Dataset record id: teacher::codenet_0a0644bb05461909_variant_b::grounded_direct_v1
 * sample_id: codenet_0a0644bb05461909_variant_b
 * split: train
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
int smooth_bucket_sort_rows(const float *src, float *dst, int rows, int cols, int bucket_count)
{
    enum { MAX_BUCKETS = 32, MAX_COLS = 512 };
    float buckets[MAX_BUCKETS][MAX_COLS];
    int counts[MAX_BUCKETS];
    int r, c, dr, dc, b, k, pos;

    if (!src || !dst || rows <= 0 || cols <= 0 || bucket_count <= 0) {
        return -1;
    }
    if (cols > MAX_COLS) {
        return -2;
    }
    if (bucket_count > MAX_BUCKETS) {
        bucket_count = MAX_BUCKETS;
    }

    for (r = 0; r < rows; ++r) {
        for (c = 0; c < cols; ++c) {
            float sum = 0.0f;
            int cnt = 0;
            for (dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                for (dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    sum += src[rr * cols + cc];
                    ++cnt;
                }
            }
            dst[r * cols + c] = (cnt > 0) ? (sum / (float)cnt) : src[r * cols + c];
        }
    }

    for (r = 0; r < rows; ++r) {
        float row_min = dst[r * cols];
        float row_max = dst[r * cols];

        for (c = 1; c < cols; ++c) {
            float v = dst[r * cols + c];
            if (v < row_min) {
                row_min = v;
            }
            if (v > row_max) {
                row_max = v;
            }
        }

        for (b = 0; b < bucket_count; ++b) {
            counts[b] = 0;
        }

        if (row_max == row_min) {
            for (c = 0; c < cols; ++c) {
                dst[r * cols + c] = row_min;
            }
            continue;
        }

        for (c = 0; c < cols; ++c) {
            float v = dst[r * cols + c];
            int idx = (int)(((v - row_min) * (float)bucket_count) / (row_max - row_min));
            if (idx < 0) {
                idx = 0;
            }
            if (idx >= bucket_count) {
                idx = bucket_count - 1;
            }
            buckets[idx][counts[idx]] = v;
            ++counts[idx];
        }

        for (b = 0; b < bucket_count; ++b) {
            for (c = 1; c < counts[b]; ++c) {
                float key = buckets[b][c];
                k = c - 1;
                while (k >= 0 && buckets[b][k] > key) {
                    buckets[b][k + 1] = buckets[b][k];
                    --k;
                }
                buckets[b][k + 1] = key;
            }
        }

        pos = 0;
        for (b = 0; b < bucket_count; ++b) {
            for (c = 0; c < counts[b]; ++c) {
                dst[r * cols + pos] = buckets[b][c];
                ++pos;
            }
        }
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int smooth_bucket_sort_rows(const float *src, float *dst, int rows, int cols, int bucket_count)
{
    float buckets[32][512];
    int counts[32];
    int r, c, dr, dc, b, k, pos;

    if (!src || !dst || rows <= 0 || cols <= 0 || bucket_count <= 0) {
        return -1;
    }
    if (cols > 512) {
        return -2;
    }
    if (bucket_count > 32) {
        bucket_count = 32;
    }

    if (src == dst) {
        for (r = 0; r < rows; ++r) {
            for (c = 0; c < cols; ++c) {
                float sum = 0.0f;
                int cnt = 0;
                for (dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }
                    for (dc = -1; dc <= 1; ++dc) {
                        int cc = c + dc;
                        if (cc < 0 || cc >= cols) {
                            continue;
                        }
                        sum += src[rr * cols + cc];
                        ++cnt;
                    }
                }
                dst[r * cols + c] = (cnt > 0) ? (sum / (float)cnt) : src[r * cols + c];
            }
        }
    } else {
        for (r = 0; r < rows; ++r) {
            if (r > 0 && r < rows - 1 && cols > 2) {
                {
                    float sum = 0.0f;
                    int cnt = 0;
                    c = 0;
                    for (dr = -1; dr <= 1; ++dr) {
                        int rr = r + dr;
                        if (rr < 0 || rr >= rows) {
                            continue;
                        }
                        for (dc = -1; dc <= 1; ++dc) {
                            int cc = c + dc;
                            if (cc < 0 || cc >= cols) {
                                continue;
                            }
                            sum += src[rr * cols + cc];
                            ++cnt;
                        }
                    }
                    dst[r * cols + c] = (cnt > 0) ? (sum / (float)cnt) : src[r * cols + c];
                }

                const float *row_m1 = src + (r - 1) * cols;
                const float *row_0 = src + r * cols;
                const float *row_p1 = src + (r + 1) * cols;

                c = 1;
                while (c < cols - 1) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

                    vfloat32m1_t v0 = __riscv_vle32_v_f32m1(row_m1 + c - 1, vl);
                    vfloat32m1_t v1 = __riscv_vle32_v_f32m1(row_m1 + c, vl);
                    vfloat32m1_t v2 = __riscv_vle32_v_f32m1(row_m1 + c + 1, vl);
                    vfloat32m1_t v3 = __riscv_vle32_v_f32m1(row_0 + c - 1, vl);
                    vfloat32m1_t v4 = __riscv_vle32_v_f32m1(row_0 + c, vl);
                    vfloat32m1_t v5 = __riscv_vle32_v_f32m1(row_0 + c + 1, vl);
                    vfloat32m1_t v6 = __riscv_vle32_v_f32m1(row_p1 + c - 1, vl);
                    vfloat32m1_t v7 = __riscv_vle32_v_f32m1(row_p1 + c, vl);
                    vfloat32m1_t v8 = __riscv_vle32_v_f32m1(row_p1 + c + 1, vl);

                    vfloat32m1_t sum = __riscv_vfadd_vv_f32m1(v0, v1, vl);
                    sum = __riscv_vfadd_vv_f32m1(sum, v2, vl);
                    sum = __riscv_vfadd_vv_f32m1(sum, v3, vl);
                    sum = __riscv_vfadd_vv_f32m1(sum, v4, vl);
                    sum = __riscv_vfadd_vv_f32m1(sum, v5, vl);
                    sum = __riscv_vfadd_vv_f32m1(sum, v6, vl);
                    sum = __riscv_vfadd_vv_f32m1(sum, v7, vl);
                    sum = __riscv_vfadd_vv_f32m1(sum, v8, vl);
                    sum = __riscv_vfmul_vf_f32m1(sum, 0.1111111111111111f, vl);

                    __riscv_vse32_v_f32m1(dst + r * cols + c, sum, vl);
                    c += (int)vl;
                }

                {
                    float sum = 0.0f;
                    int cnt = 0;
                    c = cols - 1;
                    for (dr = -1; dr <= 1; ++dr) {
                        int rr = r + dr;
                        if (rr < 0 || rr >= rows) {
                            continue;
                        }
                        for (dc = -1; dc <= 1; ++dc) {
                            int cc = c + dc;
                            if (cc < 0 || cc >= cols) {
                                continue;
                            }
                            sum += src[rr * cols + cc];
                            ++cnt;
                        }
                    }
                    dst[r * cols + c] = (cnt > 0) ? (sum / (float)cnt) : src[r * cols + c];
                }
            } else {
                for (c = 0; c < cols; ++c) {
                    float sum = 0.0f;
                    int cnt = 0;
                    for (dr = -1; dr <= 1; ++dr) {
                        int rr = r + dr;
                        if (rr < 0 || rr >= rows) {
                            continue;
                        }
                        for (dc = -1; dc <= 1; ++dc) {
                            int cc = c + dc;
                            if (cc < 0 || cc >= cols) {
                                continue;
                            }
                            sum += src[rr * cols + cc];
                            ++cnt;
                        }
                    }
                    dst[r * cols + c] = (cnt > 0) ? (sum / (float)cnt) : src[r * cols + c];
                }
            }
        }
    }

    for (r = 0; r < rows; ++r) {
        float row_min = dst[r * cols];
        float row_max = dst[r * cols];

        for (c = 1; c < cols; ++c) {
            float v = dst[r * cols + c];
            if (v < row_min) {
                row_min = v;
            }
            if (v > row_max) {
                row_max = v;
            }
        }

        for (b = 0; b < bucket_count; ++b) {
            counts[b] = 0;
        }

        if (row_max == row_min) {
            for (c = 0; c < cols; ++c) {
                dst[r * cols + c] = row_min;
            }
            continue;
        }

        for (c = 0; c < cols; ++c) {
            float v = dst[r * cols + c];
            int idx = (int)(((v - row_min) * (float)bucket_count) / (row_max - row_min));
            if (idx < 0) {
                idx = 0;
            }
            if (idx >= bucket_count) {
                idx = bucket_count - 1;
            }
            buckets[idx][counts[idx]] = v;
            ++counts[idx];
        }

        for (b = 0; b < bucket_count; ++b) {
            for (c = 1; c < counts[b]; ++c) {
                float key = buckets[b][c];
                k = c - 1;
                while (k >= 0 && buckets[b][k] > key) {
                    buckets[b][k + 1] = buckets[b][k];
                    --k;
                }
                buckets[b][k + 1] = key;
            }
        }

        pos = 0;
        for (b = 0; b < bucket_count; ++b) {
            for (c = 0; c < counts[b]; ++c) {
                dst[r * cols + pos] = buckets[b][c];
                ++pos;
            }
        }
    }

    return 0;
}
