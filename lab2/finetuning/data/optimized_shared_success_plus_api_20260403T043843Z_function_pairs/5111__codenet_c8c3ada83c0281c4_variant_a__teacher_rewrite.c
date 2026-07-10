/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5111
 * Dataset record id: teacher::codenet_c8c3ada83c0281c4_variant_a::grounded_direct_v1
 * sample_id: codenet_c8c3ada83c0281c4_variant_a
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
long long update_strided_signal(int *data, const int *bias, int length, int stride, int floor_value) {
    long long total = 0;
    for (int i = length - 1; i >= 0; --i) {
        int idx = i * stride;
        int v = data[idx] + bias[i];

        if (v < floor_value) {
            v = floor_value;
        } else if ((v & 1) == 0) {
            v -= (i & 3);
        } else {
            v += (i % 3);
        }

        data[idx] = v;
        total += v;
    }
    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long update_strided_signal(int *data, const int *bias, int length, int stride, int floor_value)
{
    if (length <= 0) {
        return 0;
    }

    if (stride == 0) {
        long long total = 0;
        for (int i = length - 1; i >= 0; --i) {
            int v = data[0] + bias[i];
            if (v < floor_value) {
                v = floor_value;
            } else if ((v & 1) == 0) {
                v -= (i & 3);
            } else {
                v += (i % 3);
            }
            data[0] = v;
            total += (long long)v;
        }
        return total;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)length);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    int i = 0;
    while (i < length) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(length - i));
        vint32m1_t vdata =
            __riscv_vlse32_v_i32m1(data + (ptrdiff_t)i * (ptrdiff_t)stride, byte_stride, vl);
        vint32m1_t vbias = __riscv_vle32_v_i32m1(bias + i, vl);
        vint32m1_t v = __riscv_vadd_vv_i32m1(vdata, vbias, vl);

        vbool32_t m_ge_floor = __riscv_vmsge_vx_i32m1_b32(v, floor_value, vl);
        vbool32_t m_lt_floor = __riscv_vmslt_vx_i32m1_b32(v, floor_value, vl);
        v = __riscv_vmerge_vxm_i32m1(v, floor_value, m_lt_floor, vl);

        vint32m1_t vand1 = __riscv_vand_vx_i32m1(v, 1, vl);
        vbool32_t meven = __riscv_vmseq_vx_i32m1_b32(vand1, 0, vl);
        vbool32_t modd = __riscv_vmsne_vx_i32m1_b32(vand1, 0, vl);
        vbool32_t m_even = __riscv_vmand_mm_b32(m_ge_floor, meven, vl);
        vbool32_t m_odd = __riscv_vmand_mm_b32(m_ge_floor, modd, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vi = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
        vuint32m1_t vmod4_u = __riscv_vand_vx_u32m1(vi, 3u, vl);
        vuint32m1_t vmod3_u = __riscv_vremu_vx_u32m1(vi, 3u, vl);
        vint32m1_t vmod4 = __riscv_vreinterpret_v_u32m1_i32m1(vmod4_u);
        vint32m1_t vmod3 = __riscv_vreinterpret_v_u32m1_i32m1(vmod3_u);

        vint32m1_t veven = __riscv_vsub_vv_i32m1(v, vmod4, vl);
        v = __riscv_vmerge_vvm_i32m1(v, veven, m_even, vl);
        vint32m1_t vodd = __riscv_vadd_vv_i32m1(v, vmod3, vl);
        v = __riscv_vmerge_vvm_i32m1(v, vodd, m_odd, vl);

        __riscv_vsse32_v_i32m1(data + (ptrdiff_t)i * (ptrdiff_t)stride, byte_stride, v, vl);

        vint64m2_t v64 = __riscv_vwadd_vx_i64m2(v, 0, vl);
        vacc = __riscv_vadd_vv_i64m2(vacc, v64, vl);

        i += (int)vl;
    }

    vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero64, vlmax);
    return __riscv_vmv_x_s_i64m1_i64(vred);
}
