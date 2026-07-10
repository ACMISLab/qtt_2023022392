/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0471
 * Dataset record id: teacher::codenet_0cc990a541455970_variant_a::grounded_direct_v1
 * sample_id: codenet_0cc990a541455970_variant_a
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
int refine_signal_stride(const int *src, int n, int stride, int threshold, int *mask, long long *energy)
{
    int i, j;
    int kept = 0;
    long long acc = 0;
    long long band = (long long)threshold;

    if (!src || !mask || !energy || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }
    if (band < 0) {
        band = -band;
    }

    for (i = 0; i < n; ++i) {
        long long av = (long long)src[i];
        if (av < 0) {
            av = -av;
        }
        mask[i] = (av >= band) ? 1 : 0;
    }

    for (i = 0; i < n; ++i) {
        if (!mask[i]) {
            continue;
        }

        int base = src[i];
        long long abase = (long long)base;
        if (abase < 0) {
            abase = -abase;
        }

        for (j = i + stride; j < n; j += stride) {
            long long diff = (long long)src[j] - (long long)base;
            if (diff < 0) {
                diff = -diff;
            }
            if (diff <= band && ((src[j] >= 0) == (base >= 0))) {
                long long aj = (long long)src[j];
                if (aj < 0) {
                    aj = -aj;
                }
                if (aj <= abase) {
                    mask[j] = 0;
                }
            }
        }
    }

    for (i = 0; i < n; ++i) {
        if (mask[i]) {
            const int *p = src + i;
            long long left = (i - stride >= 0) ? (long long)*(p - stride) : (long long)*p;
            long long right = (i + stride < n) ? (long long)*(p + stride) : (long long)*p;
            long long grad = right - left;
            long long val = (long long)*p;

            if (grad < 0) {
                grad = -grad;
            }
            if (val < 0) {
                val = -val;
            }

            acc += grad + val * (long long)(i + 1);
            kept++;
        }
    }

    *energy = acc;
    return kept;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int refine_signal_stride(const int *src, int n, int stride, int threshold, int *mask, long long *energy)
{
    int i, j;
    int kept = 0;
    long long acc = 0;
    long long band = (long long)threshold;

    if (!src || !mask || !energy || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }
    if (band < 0) {
        band = -band;
    }

    for (i = 0; i < n; ++i) {
        long long av = (long long)src[i];
        if (av < 0) {
            av = -av;
        }
        mask[i] = (av >= band) ? 1 : 0;
    }

    for (i = 0; i < n; ++i) {
        if (!mask[i]) {
            continue;
        }

        int base = src[i];
        long long abase = (long long)base;
        if (abase < 0) {
            abase = -abase;
        }

        for (j = i + stride; j < n; j += stride) {
            long long diff = (long long)src[j] - (long long)base;
            if (diff < 0) {
                diff = -diff;
            }
            if (diff <= band && ((src[j] >= 0) == (base >= 0))) {
                long long aj = (long long)src[j];
                if (aj < 0) {
                    aj = -aj;
                }
                if (aj <= abase) {
                    mask[j] = 0;
                }
            }
        }
    }

    {
        int64_t contrib_buf[128];
        int contrib_count = 0;

        for (i = 0; i < n; ++i) {
            if (mask[i]) {
                const int *p = src + i;
                long long left = (i - stride >= 0) ? (long long)*(p - stride) : (long long)*p;
                long long right = (i + stride < n) ? (long long)*(p + stride) : (long long)*p;
                long long grad = right - left;
                long long val = (long long)*p;
                long long contrib;

                if (grad < 0) {
                    grad = -grad;
                }
                if (val < 0) {
                    val = -val;
                }

                contrib = grad + val * (long long)(i + 1);
                contrib_buf[contrib_count++] = (int64_t)contrib;
                kept++;

                if (contrib_count == 128) {
                    size_t off = 0;
                    while (off < (size_t)contrib_count) {
                        size_t vl = __riscv_vsetvl_e64m1((size_t)contrib_count - off);
                        vint64m1_t v = __riscv_vle64_v_i64m1((const int64_t *)(contrib_buf + off), vl);
                        vint64m1_t z = __riscv_vmv_v_x_i64m1(0, vl);
                        vint64m1_t sumv = __riscv_vredsum_vs_i64m1_i64m1(v, z, vl);
                        int64_t lane0[1];
                        __riscv_vse64_v_i64m1(lane0, sumv, 1);
                        acc += (long long)lane0[0];
                        off += vl;
                    }
                    contrib_count = 0;
                }
            }
        }

        if (contrib_count > 0) {
            size_t off = 0;
            while (off < (size_t)contrib_count) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)contrib_count - off);
                vint64m1_t v = __riscv_vle64_v_i64m1((const int64_t *)(contrib_buf + off), vl);
                vint64m1_t z = __riscv_vmv_v_x_i64m1(0, vl);
                vint64m1_t sumv = __riscv_vredsum_vs_i64m1_i64m1(v, z, vl);
                int64_t lane0[1];
                __riscv_vse64_v_i64m1(lane0, sumv, 1);
                acc += (long long)lane0[0];
                off += vl;
            }
        }
    }

    *energy = acc;
    return kept;
}
