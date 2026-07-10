/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3039
 * Dataset record id: teacher::codenet_711869a5bfdd4bec_variant_b::grounded_direct_v1
 * sample_id: codenet_711869a5bfdd4bec_variant_b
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
int find_dense_block_run(int rows, int cols, const int matrix[rows][cols], int block_h, int block_w, int *best_row, int *best_col) {
    if (rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0 ||
        block_h > rows || block_w > cols || best_row == 0 || best_col == 0) {
        return -1;
    }

    int top = 0;
    int best_score = -1;
    int chosen_top = 0;
    int chosen_left = 0;

    while (top <= rows - block_h) {
        int left = 0;
        while (left <= cols - block_w) {
            int r = top;
            int block_score = 0;

            while (r < top + block_h) {
                int c = left;
                int run = 0;
                int max_run = 0;

                while (c < left + block_w) {
                    int active = 0;
                    int nr = r - 1;

                    while (nr <= r + 1) {
                        if (nr >= 0 && nr < rows) {
                            int nc = c - 1;
                            while (nc <= c + 1) {
                                if (nc >= 0 && nc < cols && matrix[nr][nc] != 0) {
                                    active++;
                                }
                                nc++;
                            }
                        }
                        nr++;
                    }

                    if (active >= 4) {
                        run++;
                    } else {
                        if (run > max_run) {
                            max_run = run;
                        }
                        run = 0;
                    }
                    c++;
                }

                if (run > max_run) {
                    max_run = run;
                }
                block_score += max_run;
                r++;
            }

            if (best_score <= block_score) {
                best_score = block_score;
                chosen_top = top;
                chosen_left = left;
            }
            left++;
        }
        top++;
    }

    *best_row = chosen_top;
    *best_col = chosen_left;
    return best_score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_dense_block_run(int rows, int cols, const int matrix[rows][cols], int block_h, int block_w, int *best_row, int *best_col)
{
    if (rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0 ||
        block_h > rows || block_w > cols || best_row == 0 || best_col == 0) {
        return -1;
    }

    int best_score = -1;
    int chosen_top = 0;
    int chosen_left = 0;

    for (int top = 0; top <= rows - block_h; ++top) {
        for (int left = 0; left <= cols - block_w; ++left) {
            int block_score = 0;
            const int end = left + block_w;

            for (int r = top; r < top + block_h; ++r) {
                int run = 0;
                int max_run = 0;

                int c = left;

                while (c < end && c < 1) {
                    int active = 0;
                    for (int nr = r - 1; nr <= r + 1; ++nr) {
                        if ((unsigned)nr < (unsigned)rows) {
                            const int *rowp = matrix[nr];
                            for (int nc = c - 1; nc <= c + 1; ++nc) {
                                if ((unsigned)nc < (unsigned)cols && rowp[nc] != 0) {
                                    active++;
                                }
                            }
                        }
                    }

                    if (active >= 4) {
                        run++;
                    } else {
                        if (run > max_run) {
                            max_run = run;
                        }
                        run = 0;
                    }
                    c++;
                }

                int interior_end = end;
                if (interior_end > cols - 1) {
                    interior_end = cols - 1;
                }

                const int *rowm1 = (r > 0) ? matrix[r - 1] : 0;
                const int *row0 = matrix[r];
                const int *rowp1 = (r + 1 < rows) ? matrix[r + 1] : 0;

                while (c < interior_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c));

                    vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vl);

                    if (rowm1) {
                        const int *base = rowm1 + (c - 1);
                        vint32m1_t v0 = __riscv_vle32_v_i32m1((const int32_t *)base, vl);
                        vint32m1_t v1 = __riscv_vle32_v_i32m1((const int32_t *)(base + 1), vl);
                        vint32m1_t v2 = __riscv_vle32_v_i32m1((const int32_t *)(base + 2), vl);
                        vbool32_t m0 = __riscv_vmsne_vx_i32m1_b32(v0, 0, vl);
                        vbool32_t m1 = __riscv_vmsne_vx_i32m1_b32(v1, 0, vl);
                        vbool32_t m2 = __riscv_vmsne_vx_i32m1_b32(v2, 0, vl);
                        vcnt = __riscv_vadd_vx_i32m1_m(m0, vcnt, 1, vl);
                        vcnt = __riscv_vadd_vx_i32m1_m(m1, vcnt, 1, vl);
                        vcnt = __riscv_vadd_vx_i32m1_m(m2, vcnt, 1, vl);
                    }

                    {
                        const int *base = row0 + (c - 1);
                        vint32m1_t v0 = __riscv_vle32_v_i32m1((const int32_t *)base, vl);
                        vint32m1_t v1 = __riscv_vle32_v_i32m1((const int32_t *)(base + 1), vl);
                        vint32m1_t v2 = __riscv_vle32_v_i32m1((const int32_t *)(base + 2), vl);
                        vbool32_t m0 = __riscv_vmsne_vx_i32m1_b32(v0, 0, vl);
                        vbool32_t m1 = __riscv_vmsne_vx_i32m1_b32(v1, 0, vl);
                        vbool32_t m2 = __riscv_vmsne_vx_i32m1_b32(v2, 0, vl);
                        vcnt = __riscv_vadd_vx_i32m1_m(m0, vcnt, 1, vl);
                        vcnt = __riscv_vadd_vx_i32m1_m(m1, vcnt, 1, vl);
                        vcnt = __riscv_vadd_vx_i32m1_m(m2, vcnt, 1, vl);
                    }

                    if (rowp1) {
                        const int *base = rowp1 + (c - 1);
                        vint32m1_t v0 = __riscv_vle32_v_i32m1((const int32_t *)base, vl);
                        vint32m1_t v1 = __riscv_vle32_v_i32m1((const int32_t *)(base + 1), vl);
                        vint32m1_t v2 = __riscv_vle32_v_i32m1((const int32_t *)(base + 2), vl);
                        vbool32_t m0 = __riscv_vmsne_vx_i32m1_b32(v0, 0, vl);
                        vbool32_t m1 = __riscv_vmsne_vx_i32m1_b32(v1, 0, vl);
                        vbool32_t m2 = __riscv_vmsne_vx_i32m1_b32(v2, 0, vl);
                        vcnt = __riscv_vadd_vx_i32m1_m(m0, vcnt, 1, vl);
                        vcnt = __riscv_vadd_vx_i32m1_m(m1, vcnt, 1, vl);
                        vcnt = __riscv_vadd_vx_i32m1_m(m2, vcnt, 1, vl);
                    }

                    vbool32_t active_mask = __riscv_vmsge_vx_i32m1_b32(vcnt, 4, vl);

                    size_t nbytes = (vl + 7) >> 3;
                    unsigned char mbytes[nbytes];
                    __riscv_vsm_v_b32(mbytes, active_mask, vl);
                    if (vl & 7) {
                        mbytes[nbytes - 1] &= (unsigned char)((1u << (vl & 7)) - 1u);
                    }

                    size_t nwords = (nbytes + 7) >> 3;
                    unsigned long long words[nwords];
                    for (size_t wi = 0; wi < nwords; ++wi) {
                        unsigned long long w = 0;
                        size_t off = wi * 8;
                        for (size_t bi = 0; bi < 8; ++bi) {
                            size_t idx = off + bi;
                            if (idx < nbytes) {
                                w |= (unsigned long long)mbytes[idx] << (8 * bi);
                            }
                        }
                        words[wi] = w;
                    }

                    size_t bits_last = vl - (nwords - 1) * 64;
                    int all_ones = 1;
                    int prefix = 0;
                    for (size_t wi = 0; wi < nwords; ++wi) {
                        size_t bits_in_word = (wi + 1 == nwords) ? bits_last : 64;
                        unsigned long long mask = (bits_in_word == 64)
                                                      ? ~0ULL
                                                      : ((1ULL << bits_in_word) - 1ULL);
                        unsigned long long w = words[wi] & mask;

                        if (w != mask) {
                            all_ones = 0;
                        }

                        if (prefix == (int)(wi * 64)) {
                            if (w == mask) {
                                prefix += (int)bits_in_word;
                            } else {
                                unsigned long long inv = (~w) & mask;
                                prefix += (int)__builtin_ctzll(inv);
                            }
                        }
                    }

                    int curr = 0;
                    int max_chunk = 0;
                    for (size_t wi = 0; wi < nwords; ++wi) {
                        size_t bits_in_word = (wi + 1 == nwords) ? bits_last : 64;
                        unsigned long long mask = (bits_in_word == 64)
                                                      ? ~0ULL
                                                      : ((1ULL << bits_in_word) - 1ULL);
                        unsigned long long w = words[wi] & mask;

                        if (w == 0ULL) {
                            if (curr > max_chunk) {
                                max_chunk = curr;
                            }
                            curr = 0;
                            continue;
                        }
                        if (w == mask) {
                            curr += (int)bits_in_word;
                            if (curr > max_chunk) {
                                max_chunk = curr;
                            }
                            continue;
                        }

                        unsigned long long inv = (~w) & mask;
                        int w_prefix = (int)__builtin_ctzll(inv);
                        if (curr + w_prefix > max_chunk) {
                            max_chunk = curr + w_prefix;
                        }

                        int local = 0;
                        unsigned long long t = w;
                        while (t) {
                            t &= (t << 1);
                            local++;
                        }
                        if (local > max_chunk) {
                            max_chunk = local;
                        }

                        int w_suffix;
                        if (bits_in_word == 64) {
                            w_suffix = (int)__builtin_clzll(~w);
                        } else {
                            unsigned long long shifted = w << (64 - bits_in_word);
                            w_suffix = (int)__builtin_clzll(~shifted);
                        }
                        curr = w_suffix;
                    }
                    if (curr > max_chunk) {
                        max_chunk = curr;
                    }

                    if (run + prefix > max_run) {
                        max_run = run + prefix;
                    }
                    if (max_chunk > max_run) {
                        max_run = max_chunk;
                    }

                    if (all_ones) {
                        run += (int)vl;
                    } else {
                        run = curr;
                    }

                    c += (int)vl;
                }

                while (c < end) {
                    int active = 0;
                    for (int nr = r - 1; nr <= r + 1; ++nr) {
                        if ((unsigned)nr < (unsigned)rows) {
                            const int *rowp = matrix[nr];
                            for (int nc = c - 1; nc <= c + 1; ++nc) {
                                if ((unsigned)nc < (unsigned)cols && rowp[nc] != 0) {
                                    active++;
                                }
                            }
                        }
                    }

                    if (active >= 4) {
                        run++;
                    } else {
                        if (run > max_run) {
                            max_run = run;
                        }
                        run = 0;
                    }
                    c++;
                }

                if (run > max_run) {
                    max_run = run;
                }
                block_score += max_run;
            }

            if (best_score <= block_score) {
                best_score = block_score;
                chosen_top = top;
                chosen_left = left;
            }
        }
    }

    *best_row = chosen_top;
    *best_col = chosen_left;
    return best_score;
}
