/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3819
 * Dataset record id: teacher::codenet_92577f62cdf7c7a2_variant_a::grounded_direct_v1
 * sample_id: codenet_92577f62cdf7c7a2_variant_a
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
int build_stride_profile(const int *data, int n, int stride, int *tags, int *profile) {
    if (!data || !tags || !profile || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    for (int i = 0; i < n; ++i) {
        tags[i] = 0;
        profile[i] = 0;
    }

    for (int base = 2; base <= n / base; ++base) {
        if (tags[base] != 0) {
            continue;
        }
        int start = base * base;
        for (int idx = start; idx < n; idx += base) {
            if (data[idx] >= data[base - 1]) {
                tags[idx] = 1;
            } else if (tags[idx] == 0) {
                tags[idx] = 2;
            }
        }
    }

    int sum = 0;
    for (int i = 0; i < n; i += stride) {
        int v = data[i];
        if (tags[i] == 1) {
            profile[i] = v;
            sum += v;
        } else if (tags[i] == 2) {
            profile[i] = -v;
            sum -= v;
        } else if ((i & 1) == 0) {
            profile[i] = v / 2;
            sum += profile[i];
        } else {
            profile[i] = 0;
        }
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_stride_profile(const int *data, int n, int stride, int *tags, int *profile)
{
    if (!data || !tags || !profile || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(tags + i), vz, vl);
        __riscv_vse32_v_i32m1((int32_t *)(profile + i), vz, vl);
        i += (int)vl;
    }

    for (int base = 2; base <= n / base; ++base) {
        if (tags[base] != 0) {
            continue;
        }
        int start = base * base;
        int ref = data[base - 1];
        for (int idx = start; idx < n; idx += base) {
            if (data[idx] >= ref) {
                tags[idx] = 1;
            } else if (tags[idx] == 0) {
                tags[idx] = 2;
            }
        }
    }

    int count = (n - 1) / stride + 1;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int t = 0; t < count;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - t));
        int pos = t * stride;

        vint32m1_t vdata = __riscv_vlse32_v_i32m1((const int32_t *)(data + pos), byte_stride, vl);
        vint32m1_t vtags = __riscv_vlse32_v_i32m1((const int32_t *)(tags + pos), byte_stride, vl);

        vbool32_t m_tag1 = __riscv_vmseq_vx_i32m1_b32(vtags, 1, vl);
        vbool32_t m_tag2 = __riscv_vmseq_vx_i32m1_b32(vtags, 2, vl);
        vbool32_t m_tag0 = __riscv_vmseq_vx_i32m1_b32(vtags, 0, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t voff = __riscv_vmul_vx_u32m1(vid, (uint32_t)stride, vl);
        vuint32m1_t vidx = __riscv_vadd_vx_u32m1(voff, (uint32_t)pos, vl);
        vuint32m1_t vbit = __riscv_vand_vx_u32m1(vidx, 1u, vl);
        vbool32_t m_even = __riscv_vmseq_vx_u32m1_b32(vbit, 0u, vl);
        vbool32_t m_tag0_even = __riscv_vmand_mm_b32(m_tag0, m_even, vl);

        vint32m1_t vsign = __riscv_vsra_vx_i32m1(vdata, 31, vl);
        vint32m1_t vadj = __riscv_vand_vx_i32m1(vsign, 1, vl);
        vint32m1_t vdata_adj = __riscv_vadd_vv_i32m1(vdata, vadj, vl);
        vint32m1_t vhalf = __riscv_vsra_vx_i32m1(vdata_adj, 1, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vneg = __riscv_vneg_v_i32m1(vdata, vl);

        vint32m1_t vout = vzero;
        vout = __riscv_vmerge_vvm_i32m1(vout, vhalf, m_tag0_even, vl);
        vout = __riscv_vmerge_vvm_i32m1(vout, vneg, m_tag2, vl);
        vout = __riscv_vmerge_vvm_i32m1(vout, vdata, m_tag1, vl);

        __riscv_vsse32_v_i32m1((int32_t *)(profile + pos), byte_stride, vout, vl);
        vsum = __riscv_vadd_vv_i32m1(vsum, vout, vl);

        t += (int)vl;
    }

    __riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
    int sum = 0;
    __riscv_vse32_v_i32m1((int32_t *)&sum, vred, 1);
    return sum;
}
