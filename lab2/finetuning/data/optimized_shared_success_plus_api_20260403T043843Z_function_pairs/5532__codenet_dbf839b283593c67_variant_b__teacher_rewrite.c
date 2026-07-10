/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5532
 * Dataset record id: teacher::codenet_dbf839b283593c67_variant_b::grounded_direct_v1
 * sample_id: codenet_dbf839b283593c67_variant_b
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
int block_jitter_stencil(const int *src, int *dst, int rows, int cols, unsigned int seed)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0) {
        return -1;
    }

    long long total_ll = (long long)rows * (long long)cols;
    if (total_ll > 2147483647LL) {
        return -1;
    }

    int total = (int)total_ll;
    for (int i = 0; i < total; ++i) {
        dst[i] = src[i];
    }

    const int block_h = 4;
    const int block_w = 4;
    unsigned int state = seed ^ ((unsigned int)rows * 1315423911u + (unsigned int)cols * 2654435761u);

    for (int br = 0; br < rows; br += block_h) {
        int h = (rows - br < block_h) ? (rows - br) : block_h;
        for (int bc = 0; bc < cols; bc += block_w) {
            int w = (cols - bc < block_w) ? (cols - bc) : block_w;
            int cells = h * w;
            int rounds = cells * 2 + 1;

            for (int t = 0; t < rounds; ++t) {
                state = state * 1664525u + 1013904223u;
                int p1 = (int)(state % (unsigned int)cells);
                state = state * 1664525u + 1013904223u;
                int p2 = (int)(state % (unsigned int)cells);

                int r1 = br + p1 / w;
                int c1 = bc + p1 % w;
                int r2 = br + p2 / w;
                int c2 = bc + p2 % w;

                int idx1 = r1 * cols + c1;
                int idx2 = r2 * cols + c2;
                int tmp = dst[idx1];
                dst[idx1] = dst[idx2];
                dst[idx2] = tmp;
            }

            for (int r = br; r < br + h; ++r) {
                for (int c = bc; c < bc + w; ++c) {
                    long long sum = 0;
                    int count = 0;
                    for (int nr = r - 1; nr <= r + 1; ++nr) {
                        for (int nc = c - 1; nc <= c + 1; ++nc) {
                            if ((unsigned int)nr < (unsigned int)rows && (unsigned int)nc < (unsigned int)cols) {
                                sum += dst[nr * cols + nc];
                                ++count;
                            }
                        }
                    }

                    int idx = r * cols + c;
                    int local_avg = (int)(sum / count);
                    dst[idx] = (dst[idx] * 3 + local_avg) / 4;
                }
            }
        }
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int block_jitter_stencil(const int *src, int *dst, int rows, int cols, unsigned int seed)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0) {
        return -1;
    }

    long long total_ll = (long long)rows * (long long)cols;
    if (total_ll > 2147483647LL) {
        return -1;
    }

    int total = (int)total_ll;
    int i = 0;
    while (i < total) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
        vint32m1_t vsrc = __riscv_vle32_v_i32m1(src + i, vl);
        __riscv_vse32_v_i32m1(dst + i, vsrc, vl);
        i += (int)vl;
    }

    const int block_h = 4;
    const int block_w = 4;
    unsigned int state = seed ^ ((unsigned int)rows * 1315423911u + (unsigned int)cols * 2654435761u);

    for (int br = 0; br < rows; br += block_h) {
        int h = (rows - br < block_h) ? (rows - br) : block_h;
        for (int bc = 0; bc < cols; bc += block_w) {
            int w = (cols - bc < block_w) ? (cols - bc) : block_w;
            int cells = h * w;
            int rounds = cells * 2 + 1;

            for (int t = 0; t < rounds; ++t) {
                state = state * 1664525u + 1013904223u;
                int p1 = (int)(state % (unsigned int)cells);
                state = state * 1664525u + 1013904223u;
                int p2 = (int)(state % (unsigned int)cells);

                int r1 = br + p1 / w;
                int c1 = bc + p1 % w;
                int r2 = br + p2 / w;
                int c2 = bc + p2 % w;

                int idx1 = r1 * cols + c1;
                int idx2 = r2 * cols + c2;
                int tmp = dst[idx1];
                dst[idx1] = dst[idx2];
                dst[idx2] = tmp;
            }

            for (int r = br; r < br + h; ++r) {
                for (int c = bc; c < bc + w; ++c) {
                    long long sum = 0;
                    int count = 0;

                    for (int nr = r - 1; nr <= r + 1; ++nr) {
                        for (int nc = c - 1; nc <= c + 1; ++nc) {
                            if ((unsigned int)nr < (unsigned int)rows && (unsigned int)nc < (unsigned int)cols) {
                                sum += dst[nr * cols + nc];
                                ++count;
                            }
                        }
                    }

                    int idx = r * cols + c;
                    int local_avg = (int)(sum / count);
                    dst[idx] = (dst[idx] * 3 + local_avg) / 4;
                }
            }
        }
    }

    return 0;
}
