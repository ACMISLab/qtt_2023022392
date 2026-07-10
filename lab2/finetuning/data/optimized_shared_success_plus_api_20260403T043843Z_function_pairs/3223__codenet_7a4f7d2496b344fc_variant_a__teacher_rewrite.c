/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3223
 * Dataset record id: teacher::codenet_7a4f7d2496b344fc_variant_a::grounded_direct_v1
 * sample_id: codenet_7a4f7d2496b344fc_variant_a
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
int weighted_delim_pass(const int *tokens,
                        const int *values,
                        int n,
                        int value_stride,
                        int *stack_buf,
                        int stack_cap,
                        long long *score_out)
{
    long long score = 0;
    int top = 0;

    if (!tokens || !values || !stack_buf || n < 0 || value_stride <= 0 || stack_cap <= 0) {
        if (score_out) {
            *score_out = 0;
        }
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        int t = tokens[i];
        long long v = values[i * value_stride];
        if (v < 0) {
            v = -v;
        }

        if (t == 1 || t == 2 || t == 3) {
            if (top < stack_cap) {
                stack_buf[top++] = t;
                score += v * top;
            } else {
                score += v * 5;
            }
        } else if (t == -1 || t == -2 || t == -3) {
            if (top == 0) {
                score += v * 7;
            } else {
                int open_t = stack_buf[top - 1];
                --top;
                if (open_t + t == 0) {
                    score -= v;
                    if (score < 0) {
                        score = 0;
                    }
                } else {
                    score += v * 3 + top;
                }
            }
        } else if (top > 0 && (i % 3 == 0)) {
            score += v / (top + 1);
        }
    }

    for (int i = 0; i < top; ++i) {
        int idx = n - 1 - i;
        long long v = values[idx * value_stride];
        if (v < 0) {
            v = -v;
        }
        score += v * (i + 1);
    }

    if (score_out) {
        *score_out = score;
    }

    return top == 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int weighted_delim_pass(const int *tokens, const int *values, int n, int value_stride, int *stack_buf, int stack_cap, long long *score_out)
{
    long long score = 0;
    int top = 0;

    if (!tokens || !values || !stack_buf || n < 0 || value_stride <= 0 || stack_cap <= 0) {
        if (score_out) {
            *score_out = 0;
        }
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        int t = tokens[i];
        long long v = (long long)values[(ptrdiff_t)i * (ptrdiff_t)value_stride];
        if (v < 0) {
            v = -v;
        }

        if (t == 1 || t == 2 || t == 3) {
            if (top < stack_cap) {
                stack_buf[top++] = t;
                score += v * top;
            } else {
                score += v * 5;
            }
        } else if (t == -1 || t == -2 || t == -3) {
            if (top == 0) {
                score += v * 7;
            } else {
                int open_t = stack_buf[top - 1];
                --top;
                if (open_t + t == 0) {
                    score -= v;
                    if (score < 0) {
                        score = 0;
                    }
                } else {
                    score += v * 3 + top;
                }
            }
        } else if (top > 0 && (i % 3 == 0)) {
            score += v / (top + 1);
        }
    }

    if (top > 0) {
        ptrdiff_t value_byte_stride = (ptrdiff_t)value_stride * (ptrdiff_t)sizeof(int32_t);

        size_t vlmax = __riscv_vsetvl_e32m1((size_t)top);
        vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);

        for (int i = 0; i < top;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(top - i));
            int idx0 = n - 1 - i;

            vint32m1_t vv = __riscv_vlse32_v_i32m1(
                (const int32_t *)(values + (ptrdiff_t)idx0 * (ptrdiff_t)value_stride),
                -value_byte_stride,
                vl);

            vint64m2_t v64 = __riscv_vwadd_vx_i64m2(vv, 0, vl);
            vbool32_t mneg = __riscv_vmslt_vx_i64m2_b32(v64, 0, vl);
            vint64m2_t vneg = __riscv_vneg_v_i64m2(v64, vl);
            vint64m2_t vabs = __riscv_vmerge_vvm_i64m2(v64, vneg, mneg, vl);

            vuint32m1_t vidu = __riscv_vid_v_u32m1(vl);
            vuint32m1_t w32u = __riscv_vadd_vx_u32m1(vidu, (uint32_t)(i + 1), vl);
            vint32m1_t w32 = __riscv_vreinterpret_v_u32m1_i32m1(w32u);
            vint64m2_t w64 = __riscv_vwadd_vx_i64m2(w32, 0, vl);

            vint64m2_t vprod = __riscv_vmul_vv_i64m2(vabs, w64, vl);
            vsum = __riscv_vadd_vv_i64m2_tu(vsum, vsum, vprod, vl);

            i += (int)vl;
        }

        vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
        vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vsum, vzero, vlmax);
        int64_t sum_part = 0;
        __riscv_vse64_v_i64m1(&sum_part, vred, 1);
        score += (long long)sum_part;
    }

    if (score_out) {
        *score_out = score;
    }

    return top == 0;
}
