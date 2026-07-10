/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4484
 * Dataset record id: teacher::codenet_acdbcaf40e06135b_variant_a::grounded_direct_v1
 * sample_id: codenet_acdbcaf40e06135b_variant_a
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
int gcd_reduce_and_tag_stride(int *arr, int n, int stride, int threshold, unsigned char *tag) {
    if (arr == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    unsigned int g = 0;
    int i = 0;

    while (i < n) {
        int idx = i * stride;
        long long raw = (long long)arr[idx];
        unsigned int v = (raw < 0) ? (unsigned int)(-raw) : (unsigned int)raw;

        if (v != 0u) {
            if (g == 0u) {
                g = v;
            } else {
                unsigned int a = g;
                unsigned int b = v;
                while (b != 0u) {
                    unsigned int r = a % b;
                    a = b;
                    b = r;
                }
                g = a;
            }
        }

        if (g != 0u) {
            if ((int)v >= threshold) {
                arr[idx] -= (int)g;
                if (tag != 0) {
                    tag[i] = 1;
                }
            } else {
                arr[idx] += (int)((g + (unsigned int)i) % 5u);
                if (tag != 0) {
                    tag[i] = 0;
                }
            }
        } else if (tag != 0) {
            tag[i] = 0;
        }

        i++;
    }

    return (int)g;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int gcd_reduce_and_tag_stride(int *arr, int n, int stride, int threshold, unsigned char *tag)
{
    if (arr == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    unsigned int g = 0;
    int i = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    while (i < n) {
        int idx = i * stride;
        long long raw = (long long)arr[idx];
        unsigned int v = (raw < 0) ? (unsigned int)(-raw) : (unsigned int)raw;

        if (v != 0u) {
            if (g == 0u) {
                g = v;
            } else {
                unsigned int a = g;
                unsigned int b = v;
                while (b != 0u) {
                    unsigned int r = a % b;
                    a = b;
                    b = r;
                }
                g = a;
            }
        }

        if (g != 0u) {
            if ((int)v >= threshold) {
                arr[idx] -= (int)g;
                if (tag != 0) {
                    tag[i] = 1;
                }
            } else {
                arr[idx] += (int)((g + (unsigned int)i) % 5u);
                if (tag != 0) {
                    tag[i] = 0;
                }
            }
        } else if (tag != 0) {
            tag[i] = 0;
        }

        ++i;
        if (g == 1u) {
            break;
        }
    }

    while (g == 1u && i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        int *base = arr + (ptrdiff_t)i * (ptrdiff_t)stride;
        vint32m1_t vraw = __riscv_vlse32_v_i32m1(base, byte_stride, vl);

        vint32m1_t sign = __riscv_vsra_vx_i32m1(vraw, 31, vl);
        vint32m1_t vabs = __riscv_vxor_vv_i32m1(vraw, sign, vl);
        vabs = __riscv_vsub_vv_i32m1(vabs, sign, vl);

        vbool32_t m_hi = __riscv_vmsge_vx_i32m1_b32(vabs, threshold, vl);

        vint32m1_t vminus = __riscv_vsub_vx_i32m1(vraw, 1, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vidx = __riscv_vadd_vx_u32m1(vid, (unsigned int)i + 1u, vl);
        vuint32m1_t vmod_u = __riscv_vremu_vx_u32m1(vidx, 5u, vl);
        vint32m1_t vmod = __riscv_vreinterpret_v_u32m1_i32m1(vmod_u);
        vint32m1_t vplus = __riscv_vadd_vv_i32m1(vraw, vmod, vl);

        vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vplus, vminus, m_hi, vl);
        __riscv_vsse32_v_i32m1(base, byte_stride, vout, vl);

        if (tag != 0) {
            vuint8mf4_t vtag =
                __riscv_vmerge_vxm_u8mf4(__riscv_vmv_v_x_u8mf4(0u, vl), (unsigned char)1, m_hi, vl);
            __riscv_vse8_v_u8mf4((unsigned char *)tag + (ptrdiff_t)i, vtag, vl);
        }

        i += (int)vl;
    }

    return (int)g;
}
