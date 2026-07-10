/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7335
 * Dataset record id: teacher::codenet_16033593c3e39896_variant_b::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_16033593c3e39896_variant_b
 * split: test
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
void block_neighbor_mix_state(const unsigned int *src,
                              unsigned int *dst,
                              int rows,
                              int cols,
                              int stride,
                              unsigned int kk,
                              unsigned int nn)
{
    unsigned long long h[8];
    const unsigned long long iv[8] = {
        0x6a09e667f3bcc908ULL, 0xbb67ae8584caa73bULL,
        0x3c6ef372fe94f82bULL, 0xa54ff53a5f1d36f1ULL,
        0x510e527fade682d1ULL, 0x9b05688c2b3e6c1fULL,
        0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL
    };
    int i;

    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols) {
        return;
    }

    for (i = 0; i < 8; ++i) {
        h[i] = iv[i];
    }
    h[0] ^= 0x01010000ULL ^ ((unsigned long long)kk << 8) ^ (unsigned long long)nn;

    for (int br = 0; br < rows; br += 2) {
        for (int bc = 0; bc < cols; bc += 2) {
            unsigned long long tile_sum = 0;

            for (int r = br; r < br + 2 && r < rows; ++r) {
                for (int c = bc; c < bc + 2 && c < cols; ++c) {
                    unsigned long long neigh_sum = 0;
                    unsigned int neigh_cnt = 0;

                    for (int dr = -1; dr <= 1; ++dr) {
                        int rr = r + dr;
                        if (rr < 0 || rr >= rows) {
                            continue;
                        }
                        for (int dc = -1; dc <= 1; ++dc) {
                            int cc = c + dc;
                            if (cc < 0 || cc >= cols) {
                                continue;
                            }
                            neigh_sum += src[rr * stride + cc];
                            ++neigh_cnt;
                        }
                    }

                    if (neigh_cnt > 0) {
                        unsigned long long smooth = neigh_sum / (unsigned long long)neigh_cnt;
                        int lane = (r + c) & 7;
                        h[lane] ^= smooth + ((unsigned long long)(r + 1) << 32) + (unsigned long long)(c + 1);
                        h[(lane + 5) & 7] += (smooth << ((lane & 3) + 1)) ^ h[lane];
                        dst[r * stride + c] = (unsigned int)(smooth ^ (h[(lane + 2) & 7] & 0xffffULL));
                        tile_sum += smooth;
                    }
                }
            }

            {
                int block_lane = ((br >> 1) + (bc >> 1)) & 7;
                h[block_lane] ^= tile_sum + (h[(block_lane + 1) & 7] >> 1);
                h[(block_lane + 3) & 7] += (tile_sum << ((block_lane & 1) + 1));
            }
        }
    }

    for (i = 0; i < cols && i < 8; ++i) {
        dst[i] ^= (unsigned int)(h[i] & 0xffffffffULL);
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void block_neighbor_mix_state(const unsigned int *src,
                              unsigned int *dst,
                              int rows,
                              int cols,
                              int stride,
                              unsigned int kk,
                              unsigned int nn)
{
    unsigned long long h[8];
    const unsigned long long iv[8] = {
        0x6a09e667f3bcc908ULL, 0xbb67ae8584caa73bULL,
        0x3c6ef372fe94f82bULL, 0xa54ff53a5f1d36f1ULL,
        0x510e527fade682d1ULL, 0x9b05688c2b3e6c1fULL,
        0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL
    };

    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols) {
        return;
    }

    for (int i = 0; i < 8; ++i) {
        h[i] = iv[i];
    }
    h[0] ^= 0x01010000ULL ^ ((unsigned long long)kk << 8) ^ (unsigned long long)nn;

    for (int br = 0; br < rows; br += 2) {
        for (int bc = 0; bc < cols; bc += 2) {
            unsigned long long tile_sum = 0;

            for (int r = br; r < br + 2 && r < rows; ++r) {
                for (int c = bc; c < bc + 2 && c < cols; ++c) {
                    unsigned long long neigh_sum = 0;
                    unsigned int neigh_cnt = 0;

                    for (int dr = -1; dr <= 1; ++dr) {
                        int rr = r + dr;
                        if (rr < 0 || rr >= rows) {
                            continue;
                        }

                        int c0 = c - 1;
                        int c1 = c + 1;
                        if (c0 < 0) {
                            c0 = 0;
                        }
                        if (c1 >= cols) {
                            c1 = cols - 1;
                        }

                        int len = c1 - c0 + 1;
                        size_t vl = __riscv_vsetvl_e32m1((size_t)len);
                        vuint32m1_t vrow = __riscv_vle32_v_u32m1((const uint32_t *)(src + rr * stride + c0), vl);
                        vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0, vl);
                        vuint32m1_t vsumv = __riscv_vredsum_vs_u32m1_u32m1(vrow, vzero, vl);
                        uint32_t row_sum = __riscv_vmv_x_s_u32m1_u32(vsumv);

                        neigh_sum += (unsigned long long)row_sum;
                        neigh_cnt += (unsigned int)len;
                    }

                    if (neigh_cnt > 0) {
                        unsigned long long smooth = neigh_sum / (unsigned long long)neigh_cnt;
                        int lane = (r + c) & 7;
                        h[lane] ^= smooth + ((unsigned long long)(r + 1) << 32) + (unsigned long long)(c + 1);
                        h[(lane + 5) & 7] += (smooth << ((lane & 3) + 1)) ^ h[lane];
                        dst[r * stride + c] = (unsigned int)(smooth ^ (h[(lane + 2) & 7] & 0xffffULL));
                        tile_sum += smooth;
                    }
                }
            }

            {
                int block_lane = ((br >> 1) + (bc >> 1)) & 7;
                h[block_lane] ^= tile_sum + (h[(block_lane + 1) & 7] >> 1);
                h[(block_lane + 3) & 7] += (tile_sum << ((block_lane & 1) + 1));
            }
        }
    }

    for (int i = 0; i < cols && i < 8; ++i) {
        dst[i] ^= (unsigned int)(h[i] & 0xffffffffULL);
    }
}
