/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4132
 * Dataset record id: teacher::codenet_9e832914522ee82c_variant_a::grounded_direct_v1
 * sample_id: codenet_9e832914522ee82c_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
long long transform_strided_modexp(const long long *input, const unsigned long long *exponents, long long *output, int length, int stride, long long base, long long mod, long long threshold) {
    if (!input || !exponents || !output || length <= 0 || stride <= 0 || mod <= 1) {
        return 0;
    }

    unsigned long long umod = (unsigned long long)mod;
    long long base_mod = base % mod;
    if (base_mod < 0) {
        base_mod += mod;
    }
    unsigned long long base_norm = (unsigned long long)base_mod;
    unsigned long long sum = 0;

    for (int i = 0; i < length; ++i) {
        unsigned long long ret = 1ULL % umod;
        unsigned long long cur = base_norm;
        unsigned long long exp = exponents[i];

        while (exp != 0ULL) {
            if ((exp & 1ULL) != 0ULL) {
                unsigned long long acc = 0;
                unsigned long long a = ret;
                unsigned long long b = cur;
                while (b != 0ULL) {
                    if ((b & 1ULL) != 0ULL) {
                        if (acc >= umod - a) {
                            acc = acc - (umod - a);
                        } else {
                            acc += a;
                        }
                    }
                    b >>= 1ULL;
                    if (a >= umod - a) {
                        a = a - (umod - a);
                    } else {
                        a += a;
                    }
                }
                ret = acc;
            }

            {
                unsigned long long acc = 0;
                unsigned long long a = cur;
                unsigned long long b = cur;
                while (b != 0ULL) {
                    if ((b & 1ULL) != 0ULL) {
                        if (acc >= umod - a) {
                            acc = acc - (umod - a);
                        } else {
                            acc += a;
                        }
                    }
                    b >>= 1ULL;
                    if (a >= umod - a) {
                        a = a - (umod - a);
                    } else {
                        a += a;
                    }
                }
                cur = acc;
            }

            exp >>= 1ULL;
        }

        int idx = i * stride;
        long long v = input[idx] % mod;
        if (v < 0) {
            v += mod;
        }

        unsigned long long x = (unsigned long long)v;
        unsigned long long y;

        if (input[idx] > threshold) {
            y = (x >= ret) ? (x - ret) : (x + umod - ret);
        } else {
            if (x >= umod - ret) {
                y = x - (umod - ret);
            } else {
                y = x + ret;
            }
        }

        output[idx] = (long long)y;
        if (sum >= umod - y) {
            sum = sum - (umod - y);
        } else {
            sum += y;
        }
    }

    return (long long)sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long transform_strided_modexp(const long long *input, const unsigned long long *exponents, long long *output, int length, int stride, long long base, long long mod, long long threshold)
{
    if (!input || !exponents || !output || length <= 0 || stride <= 0 || mod <= 1) {
        return 0;
    }

    unsigned long long umod = (unsigned long long)mod;
    long long base_mod = base % mod;
    if (base_mod < 0) {
        base_mod += mod;
    }
    unsigned long long base_norm = (unsigned long long)base_mod;
    unsigned long long sum = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(long long);

    for (int i = 0; i < length; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(length - i));
        vint64m1_t vin = __riscv_vlse64_v_i64m1((const int64_t *)(input + (ptrdiff_t)i * (ptrdiff_t)stride), byte_stride, vl);

        long long lanes_in[vl];
        long long lanes_out[vl];
        __riscv_vse64_v_i64m1((int64_t *)lanes_in, vin, vl);

        for (size_t j = 0; j < vl; ++j) {
            int idx = i + (int)j;
            unsigned long long ret = 1ULL % umod;
            unsigned long long cur = base_norm;
            unsigned long long exp = exponents[idx];

            while (exp != 0ULL) {
                if ((exp & 1ULL) != 0ULL) {
                    unsigned long long acc = 0;
                    unsigned long long a = ret;
                    unsigned long long b = cur;
                    while (b != 0ULL) {
                        if ((b & 1ULL) != 0ULL) {
                            if (acc >= umod - a) {
                                acc = acc - (umod - a);
                            } else {
                                acc += a;
                            }
                        }
                        b >>= 1ULL;
                        if (a >= umod - a) {
                            a = a - (umod - a);
                        } else {
                            a += a;
                        }
                    }
                    ret = acc;
                }

                {
                    unsigned long long acc = 0;
                    unsigned long long a = cur;
                    unsigned long long b = cur;
                    while (b != 0ULL) {
                        if ((b & 1ULL) != 0ULL) {
                            if (acc >= umod - a) {
                                acc = acc - (umod - a);
                            } else {
                                acc += a;
                            }
                        }
                        b >>= 1ULL;
                        if (a >= umod - a) {
                            a = a - (umod - a);
                        } else {
                            a += a;
                        }
                    }
                    cur = acc;
                }

                exp >>= 1ULL;
            }

            long long raw = lanes_in[j];
            long long v = raw % mod;
            if (v < 0) {
                v += mod;
            }

            unsigned long long x = (unsigned long long)v;
            unsigned long long y;
            if (raw > threshold) {
                y = (x >= ret) ? (x - ret) : (x + umod - ret);
            } else {
                y = (x >= umod - ret) ? (x - (umod - ret)) : (x + ret);
            }

            lanes_out[j] = (long long)y;
            if (sum >= umod - y) {
                sum = sum - (umod - y);
            } else {
                sum += y;
            }
        }

        vint64m1_t vout = __riscv_vle64_v_i64m1((const int64_t *)lanes_out, vl);
        __riscv_vsse64_v_i64m1((int64_t *)(output + (ptrdiff_t)i * (ptrdiff_t)stride), byte_stride, vout, vl);

        i += (int)vl;
    }

    return (long long)sum;
}
