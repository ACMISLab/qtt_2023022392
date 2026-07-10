/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2692
 * Dataset record id: teacher::codenet_62f39019b4482b57_variant_b::grounded_direct_v1
 * sample_id: codenet_62f39019b4482b57_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
void sieve_weighted_neighborhood(const float *input, float *output, int rows, int cols, int in_stride, int out_stride, unsigned char *active) {
    if (!input || !output || !active || rows <= 0 || cols <= 0 || in_stride < cols || out_stride < cols) {
        return;
    }

    int total = rows * cols;
    for (int i = 0; i < total; ++i) {
        active[i] = 1u;
    }
    if (total > 0) {
        active[0] = 0u;
    }
    if (total > 1) {
        active[1] = 0u;
    }

    for (int n = 2; n < total; ++n) {
        if (!active[n]) {
            continue;
        }
        for (int multiple = n + n; multiple < total; multiple += n) {
            active[multiple] = 0u;
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            float sum = 0.0f;
            int count = 0;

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
                    int linear = rr * cols + cc;
                    if (active[linear]) {
                        sum += input[rr * in_stride + cc];
                        ++count;
                    }
                }
            }

            output[r * out_stride + c] = (count > 0) ? (sum / (float)count) : 0.0f;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sieve_weighted_neighborhood(const float *input, float *output, int rows, int cols, int in_stride, int out_stride, unsigned char *active)
{
    if (!input || !output || !active || rows <= 0 || cols <= 0 || in_stride < cols || out_stride < cols) {
        return;
    }

    int total = rows * cols;
    {
        int i = 0;
        while (i < total) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)(total - i));
            vuint8m1_t ones = __riscv_vmv_v_x_u8m1(1u, vl);
            __riscv_vse8_v_u8m1(active + i, ones, vl);
            i += (int)vl;
        }
    }
    if (total > 0) {
        active[0] = 0u;
    }
    if (total > 1) {
        active[1] = 0u;
    }

    for (int n = 2; n < total; ++n) {
        if (!active[n]) {
            continue;
        }
        for (int multiple = n + n; multiple < total; multiple += n) {
            active[multiple] = 0u;
        }
    }

    float masked_buf[cols];
    float flag_buf[cols];

    float hsum_buf0[cols], hsum_buf1[cols], hsum_buf2[cols];
    float hcnt_buf0[cols], hcnt_buf1[cols], hcnt_buf2[cols];
    float vsum_row[cols], vcnt_row[cols];

    float *hsum_prev = hsum_buf0;
    float *hsum_cur = hsum_buf1;
    float *hsum_next = hsum_buf2;
    float *hcnt_prev = hcnt_buf0;
    float *hcnt_cur = hcnt_buf1;
    float *hcnt_next = hcnt_buf2;

    for (int c = 0; c < cols; ++c) {
        hsum_prev[c] = 0.0f;
        hcnt_prev[c] = 0.0f;
    }

    {
        int rr = 0;
        if (rr < 0 || rr >= rows) {
            for (int c = 0; c < cols; ++c) {
                hsum_cur[c] = 0.0f;
                hcnt_cur[c] = 0.0f;
            }
        } else {
            int base_linear = rr * cols;
            int base_in = rr * in_stride;
            for (int c = 0; c < cols; ++c) {
                if (active[base_linear + c]) {
                    masked_buf[c] = input[base_in + c];
                    flag_buf[c] = 1.0f;
                } else {
                    masked_buf[c] = 0.0f;
                    flag_buf[c] = 0.0f;
                }
            }

            if (cols == 1) {
                hsum_cur[0] = masked_buf[0];
                hcnt_cur[0] = flag_buf[0];
            } else {
                hsum_cur[0] = masked_buf[0] + masked_buf[1];
                hcnt_cur[0] = flag_buf[0] + flag_buf[1];

                int c = 1;
                int remain = cols - 2;
                while (remain > 0) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)remain);
                    vfloat32m1_t a = __riscv_vle32_v_f32m1(masked_buf + c - 1, vl);
                    vfloat32m1_t b = __riscv_vle32_v_f32m1(masked_buf + c, vl);
                    vfloat32m1_t d = __riscv_vle32_v_f32m1(masked_buf + c + 1, vl);
                    vfloat32m1_t s = __riscv_vfadd_vv_f32m1(a, b, vl);
                    s = __riscv_vfadd_vv_f32m1(s, d, vl);
                    __riscv_vse32_v_f32m1(hsum_cur + c, s, vl);

                    vfloat32m1_t ca = __riscv_vle32_v_f32m1(flag_buf + c - 1, vl);
                    vfloat32m1_t cb = __riscv_vle32_v_f32m1(flag_buf + c, vl);
                    vfloat32m1_t cd = __riscv_vle32_v_f32m1(flag_buf + c + 1, vl);
                    vfloat32m1_t cs = __riscv_vfadd_vv_f32m1(ca, cb, vl);
                    cs = __riscv_vfadd_vv_f32m1(cs, cd, vl);
                    __riscv_vse32_v_f32m1(hcnt_cur + c, cs, vl);

                    c += (int)vl;
                    remain -= (int)vl;
                }

                hsum_cur[cols - 1] = masked_buf[cols - 2] + masked_buf[cols - 1];
                hcnt_cur[cols - 1] = flag_buf[cols - 2] + flag_buf[cols - 1];
            }
        }
    }

    {
        int rr = 1;
        if (rr < 0 || rr >= rows) {
            for (int c = 0; c < cols; ++c) {
                hsum_next[c] = 0.0f;
                hcnt_next[c] = 0.0f;
            }
        } else {
            int base_linear = rr * cols;
            int base_in = rr * in_stride;
            for (int c = 0; c < cols; ++c) {
                if (active[base_linear + c]) {
                    masked_buf[c] = input[base_in + c];
                    flag_buf[c] = 1.0f;
                } else {
                    masked_buf[c] = 0.0f;
                    flag_buf[c] = 0.0f;
                }
            }

            if (cols == 1) {
                hsum_next[0] = masked_buf[0];
                hcnt_next[0] = flag_buf[0];
            } else {
                hsum_next[0] = masked_buf[0] + masked_buf[1];
                hcnt_next[0] = flag_buf[0] + flag_buf[1];

                int c = 1;
                int remain = cols - 2;
                while (remain > 0) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)remain);
                    vfloat32m1_t a = __riscv_vle32_v_f32m1(masked_buf + c - 1, vl);
                    vfloat32m1_t b = __riscv_vle32_v_f32m1(masked_buf + c, vl);
                    vfloat32m1_t d = __riscv_vle32_v_f32m1(masked_buf + c + 1, vl);
                    vfloat32m1_t s = __riscv_vfadd_vv_f32m1(a, b, vl);
                    s = __riscv_vfadd_vv_f32m1(s, d, vl);
                    __riscv_vse32_v_f32m1(hsum_next + c, s, vl);

                    vfloat32m1_t ca = __riscv_vle32_v_f32m1(flag_buf + c - 1, vl);
                    vfloat32m1_t cb = __riscv_vle32_v_f32m1(flag_buf + c, vl);
                    vfloat32m1_t cd = __riscv_vle32_v_f32m1(flag_buf + c + 1, vl);
                    vfloat32m1_t cs = __riscv_vfadd_vv_f32m1(ca, cb, vl);
                    cs = __riscv_vfadd_vv_f32m1(cs, cd, vl);
                    __riscv_vse32_v_f32m1(hcnt_next + c, cs, vl);

                    c += (int)vl;
                    remain -= (int)vl;
                }

                hsum_next[cols - 1] = masked_buf[cols - 2] + masked_buf[cols - 1];
                hcnt_next[cols - 1] = flag_buf[cols - 2] + flag_buf[cols - 1];
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));

            vfloat32m1_t sp = __riscv_vle32_v_f32m1(hsum_prev + c, vl);
            vfloat32m1_t sc = __riscv_vle32_v_f32m1(hsum_cur + c, vl);
            vfloat32m1_t sn = __riscv_vle32_v_f32m1(hsum_next + c, vl);
            vfloat32m1_t ss = __riscv_vfadd_vv_f32m1(sp, sc, vl);
            ss = __riscv_vfadd_vv_f32m1(ss, sn, vl);
            __riscv_vse32_v_f32m1(vsum_row + c, ss, vl);

            vfloat32m1_t cp = __riscv_vle32_v_f32m1(hcnt_prev + c, vl);
            vfloat32m1_t cc = __riscv_vle32_v_f32m1(hcnt_cur + c, vl);
            vfloat32m1_t cn = __riscv_vle32_v_f32m1(hcnt_next + c, vl);
            vfloat32m1_t cs = __riscv_vfadd_vv_f32m1(cp, cc, vl);
            cs = __riscv_vfadd_vv_f32m1(cs, cn, vl);
            __riscv_vse32_v_f32m1(vcnt_row + c, cs, vl);

            c += (int)vl;
        }

        int out_base = r * out_stride;
        for (int i = 0; i < cols; ++i) {
            float cntf = vcnt_row[i];
            output[out_base + i] = (cntf > 0.0f) ? (vsum_row[i] / cntf) : 0.0f;
        }

        float *tmp_hs = hsum_prev;
        hsum_prev = hsum_cur;
        hsum_cur = hsum_next;
        hsum_next = tmp_hs;

        float *tmp_hc = hcnt_prev;
        hcnt_prev = hcnt_cur;
        hcnt_cur = hcnt_next;
        hcnt_next = tmp_hc;

        {
            int rr = r + 2;
            if (rr < 0 || rr >= rows) {
                for (int j = 0; j < cols; ++j) {
                    hsum_next[j] = 0.0f;
                    hcnt_next[j] = 0.0f;
                }
            } else {
                int base_linear = rr * cols;
                int base_in = rr * in_stride;
                for (int j = 0; j < cols; ++j) {
                    if (active[base_linear + j]) {
                        masked_buf[j] = input[base_in + j];
                        flag_buf[j] = 1.0f;
                    } else {
                        masked_buf[j] = 0.0f;
                        flag_buf[j] = 0.0f;
                    }
                }

                if (cols == 1) {
                    hsum_next[0] = masked_buf[0];
                    hcnt_next[0] = flag_buf[0];
                } else {
                    hsum_next[0] = masked_buf[0] + masked_buf[1];
                    hcnt_next[0] = flag_buf[0] + flag_buf[1];

                    int j = 1;
                    int remain = cols - 2;
                    while (remain > 0) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)remain);
                        vfloat32m1_t a = __riscv_vle32_v_f32m1(masked_buf + j - 1, vl);
                        vfloat32m1_t b = __riscv_vle32_v_f32m1(masked_buf + j, vl);
                        vfloat32m1_t d = __riscv_vle32_v_f32m1(masked_buf + j + 1, vl);
                        vfloat32m1_t s = __riscv_vfadd_vv_f32m1(a, b, vl);
                        s = __riscv_vfadd_vv_f32m1(s, d, vl);
                        __riscv_vse32_v_f32m1(hsum_next + j, s, vl);

                        vfloat32m1_t ca = __riscv_vle32_v_f32m1(flag_buf + j - 1, vl);
                        vfloat32m1_t cb = __riscv_vle32_v_f32m1(flag_buf + j, vl);
                        vfloat32m1_t cd = __riscv_vle32_v_f32m1(flag_buf + j + 1, vl);
                        vfloat32m1_t cs = __riscv_vfadd_vv_f32m1(ca, cb, vl);
                        cs = __riscv_vfadd_vv_f32m1(cs, cd, vl);
                        __riscv_vse32_v_f32m1(hcnt_next + j, cs, vl);

                        j += (int)vl;
                        remain -= (int)vl;
                    }

                    hsum_next[cols - 1] = masked_buf[cols - 2] + masked_buf[cols - 1];
                    hcnt_next[cols - 1] = flag_buf[cols - 2] + flag_buf[cols - 1];
                }
            }
        }
    }
}
