/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0413
 * Dataset record id: teacher::codenet_092ae0392922557a_variant_a::grounded_direct_v1
 * sample_id: codenet_092ae0392922557a_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
 * profile_bucket: vec1d_int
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
int score_strided_pattern_windows(const int *data, int len_data,
                                  const int *pattern, int len_pat,
                                  int stride, int base, int mod)
{
    if (data == 0 || pattern == 0 || len_data <= 0 || len_pat <= 0 ||
        stride <= 0 || base <= 0 || mod <= 1) {
        return -1;
    }

    {
        long long span = (long long)(len_pat - 1) * (long long)stride;
        if (span > (long long)len_data - 1) {
            return 0;
        }
    }

    int max_start = len_data - 1 - (len_pat - 1) * stride;

    int h = 1;
    for (int i = 0; i < len_pat - 1; ++i) {
        h = (int)(((long long)h * base) % mod);
    }

    int hash_pat = 0;
    for (int i = 0; i < len_pat; ++i) {
        int v = pattern[i] % mod;
        if (v < 0) {
            v += mod;
        }
        hash_pat = (int)(((long long)hash_pat * base + v) % mod);
    }

    int score = 0;

    for (int phase = 0; phase < stride; ++phase) {
        if (phase > max_start) {
            break;
        }

        int hash_win = 0;
        for (int i = 0; i < len_pat; ++i) {
            int v = data[phase + i * stride] % mod;
            if (v < 0) {
                v += mod;
            }
            hash_win = (int)(((long long)hash_win * base + v) % mod);
        }

        for (int start = phase; start <= max_start; start += stride) {
            if (hash_win == hash_pat) {
                int diff_sum = 0;
                for (int j = 0; j < len_pat; ++j) {
                    int delta = data[start + j * stride] - pattern[j];
                    if (delta < 0) {
                        delta = -delta;
                    }
                    diff_sum += delta;
                }

                if (diff_sum == 0) {
                    score += len_pat;
                } else if (diff_sum <= len_pat * 2) {
                    score += 1;
                }
            } else {
                int gap = hash_win - hash_pat;
                if (gap < 0) {
                    gap = -gap;
                }
                if (gap < mod / 16) {
                    score += 1;
                }
            }

            if (start + stride <= max_start) {
                int outv = data[start] % mod;
                int inv = data[start + len_pat * stride] % mod;
                if (outv < 0) {
                    outv += mod;
                }
                if (inv < 0) {
                    inv += mod;
                }

                long long next = (long long)hash_win - ((long long)outv * h) % mod;
                if (next < 0) {
                    next += mod;
                }
                hash_win = (int)((next * base + inv) % mod);
            }
        }
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int score_strided_pattern_windows(const int *data, int len_data, const int *pattern, int len_pat, int stride, int base, int mod)
{
    if (data == 0 || pattern == 0 || len_data <= 0 || len_pat <= 0 ||
        stride <= 0 || base <= 0 || mod <= 1) {
        return -1;
    }

    {
        long long span = (long long)(len_pat - 1) * (long long)stride;
        if (span > (long long)len_data - 1) {
            return 0;
        }
    }

    int max_start = len_data - 1 - (len_pat - 1) * stride;

    int h = 1;
    for (int i = 0; i < len_pat - 1; ++i) {
        h = (int)(((long long)h * base) % mod);
    }

    int hash_pat = 0;
    for (int i = 0; i < len_pat; ++i) {
        int v = pattern[i] % mod;
        if (v < 0) {
            v += mod;
        }
        hash_pat = (int)(((long long)hash_pat * base + v) % mod);
    }

    int score = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int phase = 0; phase < stride; ++phase) {
        if (phase > max_start) {
            break;
        }

        int hash_win = 0;
        for (int i = 0; i < len_pat; ++i) {
            int v = data[phase + i * stride] % mod;
            if (v < 0) {
                v += mod;
            }
            hash_win = (int)(((long long)hash_win * base + v) % mod);
        }

        for (int start = phase; start <= max_start; start += stride) {
            if (hash_win == hash_pat) {
                long long diff_sum = 0;
                int j = 0;
                while (j < len_pat) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(len_pat - j));
                    vint32m1_t vdata = __riscv_vlse32_v_i32m1(data + start + j * stride, byte_stride, vl);
                    vint32m1_t vpat = __riscv_vle32_v_i32m1(pattern + j, vl);
                    vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vdata, vpat, vl);
                    vbool32_t neg = __riscv_vmslt_vx_i32m1_b32(vdiff, 0, vl);
                    vdiff = __riscv_vneg_v_i32m1_m(neg, vdiff, vl);
                    vint64m1_t vacc = __riscv_vmv_v_x_i64m1(0, 1);
                    vint64m1_t vred = __riscv_vwredsum_vs_i32m1_i64m1(vdiff, vacc, vl);
                    int64_t part[1];
                    __riscv_vse64_v_i64m1(part, vred, 1);
                    diff_sum += (long long)part[0];
                    j += (int)vl;
                }

                if (diff_sum == 0) {
                    score += len_pat;
                } else if (diff_sum <= (long long)len_pat * 2) {
                    score += 1;
                }
            } else {
                int gap = hash_win - hash_pat;
                if (gap < 0) {
                    gap = -gap;
                }
                if (gap < mod / 16) {
                    score += 1;
                }
            }

            if (start + stride <= max_start) {
                int outv = data[start] % mod;
                int inv = data[start + len_pat * stride] % mod;
                if (outv < 0) {
                    outv += mod;
                }
                if (inv < 0) {
                    inv += mod;
                }

                long long next = (long long)hash_win - ((long long)outv * h) % mod;
                if (next < 0) {
                    next += mod;
                }
                hash_win = (int)((next * base + inv) % mod);
            }
        }
    }

    return score;
}
