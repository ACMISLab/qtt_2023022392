/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5261
 * Dataset record id: teacher::codenet_d0fa7d7e26ecca03_variant_a::grounded_direct_v1
 * sample_id: codenet_d0fa7d7e26ecca03_variant_a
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
int build_fixed6_digit_vector(const char *src, int len, int *dst, int dst_len, int stride, long *weighted_sum) {
    if (src == 0 || dst == 0 || len <= 0 || dst_len <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int slots = (dst_len - 1) / stride + 1;
    int i = 0;
    int sign = 1;
    if (src[i] == '-') {
        sign = -1;
        i++;
    } else if (src[i] == '+') {
        i++;
    }

    int dot = len;
    int p = i;
    while (p < len) {
        if (src[p] == '.') {
            dot = p;
            break;
        }
        p++;
    }

    int frac = 0;
    int count = 0;
    p = i;
    while (p < len && count < slots) {
        char c = src[p];
        if (c == '.') {
            p++;
            continue;
        }
        if (c >= '0' && c <= '9') {
            if (p > dot) {
                if (frac >= 6) {
                    p++;
                    continue;
                }
                frac++;
            }
            dst[count * stride] = c - '0';
            count++;
        }
        p++;
    }

    while (frac < 6 && count < slots) {
        dst[count * stride] = 0;
        count++;
        frac++;
    }

    long acc = 0;
    int k = 0;
    while (k < count) {
        int v = dst[k * stride];
        if ((k & 1) == 0) {
            acc += (long)(k + 1) * (long)v;
        } else {
            acc -= (long)(k + 1) * (long)v;
        }
        if (v != 0 && v < 3) {
            acc += sign;
        }
        k++;
    }

    if (weighted_sum != 0) {
        *weighted_sum = acc * sign;
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_fixed6_digit_vector(const char *src, int len, int *dst, int dst_len, int stride, long *weighted_sum)
{
    if (src == 0 || dst == 0 || len <= 0 || dst_len <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int slots = (dst_len - 1) / stride + 1;
    int i = 0;
    int sign = 1;
    if (src[i] == '-') {
        sign = -1;
        i++;
    } else if (src[i] == '+') {
        i++;
    }

    int dot = len;
    int p = i;
    while (p < len) {
        if (src[p] == '.') {
            dot = p;
            break;
        }
        p++;
    }

    int frac = 0;
    int count = 0;
    p = i;
    while (p < len && count < slots) {
        char c = src[p];
        if (c == '.') {
            p++;
            continue;
        }
        if (c >= '0' && c <= '9') {
            if (p > dot) {
                if (frac >= 6) {
                    p++;
                    continue;
                }
                frac++;
            }
            dst[count * stride] = (int)(c - '0');
            count++;
        }
        p++;
    }

    long byte_stride = (long)stride * (long)sizeof(int);
    int zeros = 6 - frac;
    if (zeros > slots - count) {
        zeros = slots - count;
    }
    for (int z = 0; z < zeros; ) {
        unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)(zeros - z));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vsse32_v_i32m1(dst + (count + z) * stride, byte_stride, vz, vl);
        z += (int)vl;
    }
    count += zeros;

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    int k = 0;
    while (k < count) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - k));

        const vint32m1_t vdig = __riscv_vlse32_v_i32m1(dst + k * stride, byte_stride, vl);
        const vint64m2_t vdig64 = __riscv_vwadd_vx_i64m2(vdig, 0, vl);

        const vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        const vint32m1_t vid_i = __riscv_vreinterpret_v_u32m1_i32m1(vid);
        const vint32m1_t vidx = __riscv_vadd_vx_i32m1(vid_i, k, vl);
        const vint32m1_t vidx1_32 = __riscv_vadd_vx_i32m1(vidx, 1, vl);
        const vint64m2_t vidx1 = __riscv_vwadd_vx_i64m2(vidx1_32, 0, vl);

        vint64m2_t vterm = __riscv_vmul_vv_i64m2(vdig64, vidx1, vl);

        vuint32m1_t vpar = __riscv_vand_vx_u32m1(vid, 1u, vl);
        vbool32_t m_odd = __riscv_vmsne_vx_u32m1_b32(vpar, 0u, vl);
        if ((k & 1) != 0) {
            m_odd = __riscv_vmnot_m_b32(m_odd, vl);
        }
        const vint64m2_t vneg = __riscv_vmul_vx_i64m2(vterm, (int64_t)-1, vl);
        vterm = __riscv_vmerge_vvm_i64m2(vterm, vneg, m_odd, vl);

        const vbool32_t m_nz = __riscv_vmsne_vx_i32m1_b32(vdig, 0, vl);
        const vbool32_t m_lt3 = __riscv_vmslt_vx_i32m1_b32(vdig, 3, vl);
        const vbool32_t m_add = __riscv_vmand_mm_b32(m_nz, m_lt3, vl);
        const vint32m1_t vadj32 =
            __riscv_vmerge_vxm_i32m1(__riscv_vmv_v_x_i32m1(0, vl), sign, m_add, vl);

        vacc = __riscv_vadd_vv_i64m2(vacc, vterm, vl);
        vacc = __riscv_vadd_vv_i64m2(vacc, __riscv_vwadd_vx_i64m2(vadj32, 0, vl), vl);
        k += (int)vl;
    }

    __riscv_vsetvl_e64m2(vlmax);
    const vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, vlmax);
    const long acc =
        (long)__riscv_vmv_x_s_i64m1_i64(__riscv_vredsum_vs_i64m2_i64m1(vacc, vzero64, vlmax));

    if (weighted_sum != 0) {
        *weighted_sum = acc * (long)sign;
    }
    return count;
}
