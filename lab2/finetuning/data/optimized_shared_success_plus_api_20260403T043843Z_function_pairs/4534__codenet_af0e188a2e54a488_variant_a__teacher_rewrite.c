/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4534
 * Dataset record id: teacher::codenet_af0e188a2e54a488_variant_a::grounded_direct_v1
 * sample_id: codenet_af0e188a2e54a488_variant_a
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
int stride_gcd_reduce_and_scale(int *data, int length, int stride, int cap) {
    if (data == 0 || length <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }
    if (cap < 0) {
        cap = -cap;
    }

    int i = 0;
    int g = 0;

    while (i < length) {
        int v = *(data + i);
        if (v < 0) {
            v = -v;
        }

        if (v != 0) {
            if (g == 0) {
                g = v;
            } else {
                int a = g;
                int b = v;
                if (b > a) {
                    int t = a;
                    a = b;
                    b = t;
                }
                while (1) {
                    int r = a % b;
                    if (r == 0) {
                        break;
                    }
                    a = b;
                    b = r;
                }
                g = b;
            }
        }

        i += stride;
    }

    if (g == 0) {
        return 0;
    }

    i = 0;
    while (i < length) {
        int v = *(data + i);
        if (v % g == 0) {
            int scaled = v / g;
            if (scaled > cap) {
                *(data + i) = cap;
            } else if (scaled < -cap) {
                *(data + i) = -cap;
            } else {
                *(data + i) = scaled;
            }
        } else {
            if (v > cap) {
                *(data + i) = cap;
            } else if (v < -cap) {
                *(data + i) = -cap;
            }
        }
        i += stride;
    }

    return g;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_gcd_reduce_and_scale(int *data, int length, int stride, int cap)
{
    if (data == 0 || length <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }
    if (cap < 0) {
        cap = -cap;
    }

    int g = 0;
    for (int i = 0; i < length; i += stride) {
        int v = data[i];
        if (v < 0) {
            v = -v;
        }

        if (v != 0) {
            if (g == 0) {
                g = v;
            } else {
                int a = g;
                int b = v;
                if (b > a) {
                    int t = a;
                    a = b;
                    b = t;
                }
                while (1) {
                    int r = a % b;
                    if (r == 0) {
                        break;
                    }
                    a = b;
                    b = r;
                }
                g = b;
            }
        }
    }

    if (g == 0) {
        return 0;
    }

    int count = (length + stride - 1) / stride;
    long byte_stride = (long)stride * (long)sizeof(int);
    for (int pos = 0; pos < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - pos));
        long long offset = (long long)pos * (long long)stride;

        vint32m1_t v = __riscv_vlse32_v_i32m1(data + offset, byte_stride, vl);
        vint32m1_t rem = __riscv_vrem_vx_i32m1(v, g, vl);
        vbool32_t m_div = __riscv_vmseq_vx_i32m1_b32(rem, 0, vl);

        vint32m1_t scaled = __riscv_vdiv_vx_i32m1(v, g, vl);
        scaled = __riscv_vmin_vx_i32m1(__riscv_vmax_vx_i32m1(scaled, -cap, vl), cap, vl);
        vint32m1_t clamped = __riscv_vmin_vx_i32m1(__riscv_vmax_vx_i32m1(v, -cap, vl), cap, vl);

        vint32m1_t out = __riscv_vmerge_vvm_i32m1(clamped, scaled, m_div, vl);
        __riscv_vsse32_v_i32m1(data + offset, byte_stride, out, vl);

        pos += (int)vl;
    }

    return g;
}
