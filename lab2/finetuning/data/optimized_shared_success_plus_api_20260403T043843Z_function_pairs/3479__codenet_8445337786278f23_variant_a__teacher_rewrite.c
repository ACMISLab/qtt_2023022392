/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3479
 * Dataset record id: teacher::codenet_8445337786278f23_variant_a::grounded_direct_v1
 * sample_id: codenet_8445337786278f23_variant_a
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
int stride_gcd_conditioned_accumulate(const int *src, int *dst, int n, int stride, int cutoff) {
    if (src == 0 || dst == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int g = 0;
    int i = 0;
    while (i < n) {
        int v = src[i * stride];
        if (v < 0) {
            v = -v;
        }

        if (v != 0) {
            if (g == 0) {
                g = v;
            } else {
                int a = g;
                int b = v;
                int shift = 0;

                while (((a | b) & 1) == 0) {
                    a >>= 1;
                    b >>= 1;
                    ++shift;
                }
                while ((a & 1) == 0) {
                    a >>= 1;
                }
                while (b != 0) {
                    while ((b & 1) == 0) {
                        b >>= 1;
                    }
                    if (a > b) {
                        int t = a;
                        a = b;
                        b = t;
                    }
                    b -= a;
                }
                g = a << shift;
            }
        }
        ++i;
    }

    if (g == 0) {
        g = 1;
    }

    int total = 0;
    i = 0;
    while (i < n) {
        int raw = src[i * stride];
        int mag = raw < 0 ? -raw : raw;
        int out = (mag >= cutoff) ? (raw - g) : (raw + g);

        if ((i & 1) != 0) {
            out += mag / g;
        }

        dst[i] = out;
        total += out;
        ++i;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_gcd_conditioned_accumulate(const int *src, int *dst, int n, int stride, int cutoff)
{
    if (src == 0 || dst == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int g = 0;
    int i = 0;
    while (i < n) {
        int v = src[(ptrdiff_t)i * (ptrdiff_t)stride];
        if (v < 0) {
            v = -v;
        }

        if (v != 0) {
            if (g == 0) {
                g = v;
            } else {
                int a = g;
                int b = v;
                int shift = 0;

                while (((a | b) & 1) == 0) {
                    a >>= 1;
                    b >>= 1;
                    ++shift;
                }
                while ((a & 1) == 0) {
                    a >>= 1;
                }
                while (b != 0) {
                    while ((b & 1) == 0) {
                        b >>= 1;
                    }
                    if (a > b) {
                        int t = a;
                        a = b;
                        b = t;
                    }
                    b -= a;
                }
                g = a << shift;
                if (g == 1) {
                    break;
                }
            }
        }
        ++i;
    }

    if (g == 0) {
        g = 1;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vraw = __riscv_vlse32_v_i32m1((const int32_t *)(src + (ptrdiff_t)i * (ptrdiff_t)stride), byte_stride, vl);

        vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vraw, 0, vl);
        vint32m1_t vneg = __riscv_vneg_v_i32m1(vraw, vl);
        vint32m1_t vmag = __riscv_vmerge_vvm_i32m1(vraw, vneg, mneg, vl);

        vbool32_t mcut = __riscv_vmsge_vx_i32m1_b32(vmag, cutoff, vl);
        vint32m1_t vraw_minus_g = __riscv_vsub_vx_i32m1(vraw, g, vl);
        vint32m1_t vraw_plus_g = __riscv_vadd_vx_i32m1(vraw, g, vl);
        vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vraw_plus_g, vraw_minus_g, mcut, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vidx = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
        vbool32_t modd = __riscv_vmsne_vx_u32m1_b32(__riscv_vand_vx_u32m1(vidx, 1u, vl), 0u, vl);

        vint32m1_t vdiv = __riscv_vdiv_vx_i32m1(vmag, g, vl);
        vint32m1_t vout_plus = __riscv_vadd_vv_i32m1(vout, vdiv, vl);
        vout = __riscv_vmerge_vvm_i32m1(vout, vout_plus, modd, vl);

        __riscv_vse32_v_i32m1((int32_t *)(dst + i), vout, vl);
        vsum = __riscv_vadd_vv_i32m1(vsum, vout, vl);

        i += (int)vl;
    }

    vint32m1_t vtotal = __riscv_vredsum_vs_i32m1_i32m1(vsum, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vtotal);
}
