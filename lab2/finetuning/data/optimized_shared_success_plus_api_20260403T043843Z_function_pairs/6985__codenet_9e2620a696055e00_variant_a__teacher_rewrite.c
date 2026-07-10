/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6985
 * Dataset record id: teacher::codenet_9e2620a696055e00_variant_a::grounded_direct_v1
 * sample_id: codenet_9e2620a696055e00_variant_a
 * split: val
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
int reduce_strided_quad_hist(const int *data, int length, int stride, int *hist, int hist_len) {
    if (!data || !hist || length <= 0 || stride <= 0 || hist_len <= 0) {
        return 0;
    }

    for (int i = 0; i < hist_len; ++i) {
        hist[i] = 0;
    }

    int score = 0;
    for (int i = 0; i + 3 * stride < length; ++i) {
        int s = data[i] + data[i + stride] + data[i + 2 * stride] + data[i + 3 * stride];
        int bin = s % hist_len;
        if (bin < 0) {
            bin += hist_len;
        }

        hist[bin] += 1;
        if (s > 0) {
            score += s;
        } else {
            score -= bin;
        }
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_strided_quad_hist(const int *data, int length, int stride, int *hist, int hist_len)
{
    if (!data || !hist || length <= 0 || stride <= 0 || hist_len <= 0) {
        return 0;
    }

    {
        int h = 0;
        while (h < hist_len) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(hist_len - h));
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(hist + h, vzero, vl);
            h += (int)vl;
        }
    }

    int count = length - 3 * stride;
    if (count <= 0) {
        return 0;
    }

    size_t vl = __riscv_vsetvlmax_e32m1();
    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vacc = vzero;

    for (int i = 0; i < count; i += (int)vl) {
        unsigned int rem = (unsigned int)(count - i);
        vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, rem, vl);

        vint32m1_t v0 = __riscv_vle32_v_i32m1_m(m, data + i, vl);
        vint32m1_t v1 = __riscv_vle32_v_i32m1_m(m, data + i + stride, vl);
        vint32m1_t v2 = __riscv_vle32_v_i32m1_m(m, data + i + 2 * stride, vl);
        vint32m1_t v3 = __riscv_vle32_v_i32m1_m(m, data + i + 3 * stride, vl);

        vint32m1_t vs = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(v0, v1, vl),
                                              __riscv_vadd_vv_i32m1(v2, v3, vl), vl);

        vint32m1_t vbin = __riscv_vrem_vx_i32m1(vs, hist_len, vl);
        vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vbin, 0, vl);
        vbin = __riscv_vadd_vx_i32m1_m(mneg, vbin, hist_len, vl);

        for (int b = 0; b < hist_len; ++b) {
            vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vbin, b, vl);
            meq = __riscv_vmand_mm_b32(meq, m, vl);
            size_t cnt = __riscv_vcpop_m_b32(meq, vl);
            hist[b] += (int)cnt;
        }

        vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(vs, 0, vl);
        vint32m1_t vneg_bin = __riscv_vneg_v_i32m1(vbin, vl);
        vint32m1_t vcontrib = __riscv_vmerge_vvm_i32m1(vneg_bin, vs, mpos, vl);
        vacc = __riscv_vadd_vv_i32m1_m(m, vacc, vcontrib, vl);
    }

    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}
