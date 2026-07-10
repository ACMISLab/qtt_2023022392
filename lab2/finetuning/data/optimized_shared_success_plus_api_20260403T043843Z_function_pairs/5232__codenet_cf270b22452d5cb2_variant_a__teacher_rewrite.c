/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5232
 * Dataset record id: teacher::codenet_cf270b22452d5cb2_variant_a::grounded_direct_v1
 * sample_id: codenet_cf270b22452d5cb2_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
long long parse_and_reduce_stride(const char *buf, int len, const int *starts, int num_starts, int stride, long long *values) {
    if (buf == 0 || starts == 0 || len <= 0 || num_starts <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    long long reduced = 0;

    for (int s = 0; s < num_starts; ++s) {
        int i = starts[s];
        if (i < 0) {
            i = 0;
        }
        if (i >= len) {
            if (values) {
                values[s] = 0;
            }
            continue;
        }

        int sign = 1;
        int seen = 0;
        long long value = 0;

        for (; i < len; i += stride) {
            char c = buf[i];

            if (!seen) {
                if (c == ' ' || c == '\t' || c == ',' || c == ';') {
                    continue;
                }
                if (c == '-') {
                    sign = -1;
                    seen = 1;
                    continue;
                }
                if (c == '+') {
                    seen = 1;
                    continue;
                }
            }

            if (c >= '0' && c <= '9') {
                value = value * 10 + (long long)(c - '0');
                seen = 1;
            } else if (seen) {
                break;
            }
        }

        value *= sign;
        if (values) {
            values[s] = value;
        }

        if (value >= 0) {
            reduced += value;
        } else {
            reduced -= value / 2;
        }
    }

    return reduced;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long parse_and_reduce_stride(const char *buf, int len, const int *starts, int num_starts, int stride, long long *values)
{
    if (buf == 0 || starts == 0 || len <= 0 || num_starts <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    size_t vlmax = __riscv_vsetvl_e64m1((size_t)num_starts);
    vint64m1_t vsum = __riscv_vmv_v_x_i64m1(0, vlmax);
    int64_t contrib_buf[vlmax];

    int s = 0;
    while (s < num_starts) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(num_starts - s));

        for (size_t lane = 0; lane < vl; ++lane) {
            int i = starts[s + (int)lane];
            if (i < 0) {
                i = 0;
            }
            if (i >= len) {
                if (values) {
                    values[s + (int)lane] = 0;
                }
                contrib_buf[lane] = 0;
                continue;
            }

            int sign = 1;
            int seen = 0;
            long long value = 0;

            for (; i < len; i += stride) {
                char c = buf[i];

                if (!seen) {
                    if (c == ' ' || c == '\t' || c == ',' || c == ';') {
                        continue;
                    }
                    if (c == '-') {
                        sign = -1;
                        seen = 1;
                        continue;
                    }
                    if (c == '+') {
                        seen = 1;
                        continue;
                    }
                }

                if (c >= '0' && c <= '9') {
                    value = value * 10 + (long long)(c - '0');
                    seen = 1;
                } else if (seen) {
                    break;
                }
            }

            value *= (long long)sign;
            if (values) {
                values[s + (int)lane] = value;
            }

            if (value >= 0) {
                contrib_buf[lane] = (int64_t)value;
            } else {
                contrib_buf[lane] = (int64_t)(-(value / 2));
            }
        }

        vint64m1_t vcontribs = __riscv_vle64_v_i64m1(contrib_buf, vl);
        vsum = __riscv_vadd_vv_i64m1(vsum, vcontribs, vl);
        s += (int)vl;
    }

    vint64m1_t vacc = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vred = __riscv_vredsum_vs_i64m1_i64m1(vsum, vacc, vlmax);
    int64_t reduced_buf[1];
    __riscv_vse64_v_i64m1(reduced_buf, vred, 1);
    return (long long)reduced_buf[0];
}
