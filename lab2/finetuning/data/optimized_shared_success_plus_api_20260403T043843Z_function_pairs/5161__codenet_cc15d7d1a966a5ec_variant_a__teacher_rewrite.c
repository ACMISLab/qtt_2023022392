/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5161
 * Dataset record id: teacher::codenet_cc15d7d1a966a5ec_variant_a::grounded_direct_v1
 * sample_id: codenet_cc15d7d1a966a5ec_variant_a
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
int sieve_weighted_stride_reduce(const int *input, int n, unsigned char *is_candidate, int stride, long long *out_sum) {
    if (n <= 0 || input == 0 || is_candidate == 0 || out_sum == 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    for (int i = 0; i < n; ++i) {
        is_candidate[i] = 1u;
    }
    if (n > 0) {
        is_candidate[0] = 0u;
    }
    if (n > 1) {
        is_candidate[1] = 0u;
    }

    for (int i = 2; i * i < n; ++i) {
        if (is_candidate[i]) {
            for (int j = i * i; j < n; j += i) {
                is_candidate[j] = 0u;
            }
        }
    }

    long long total = 0;
    int selected = 0;
    for (int i = 0; i < n; i += stride) {
        int value = *(input + i);
        if (is_candidate[i]) {
            total += (long long)value * (i + 1);
            selected++;
        } else if ((value & 1) == 0) {
            total -= (long long)(value / 2);
        } else {
            total += 1;
        }
    }

    *out_sum = total;
    return selected;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sieve_weighted_stride_reduce(const int *input, int n, unsigned char *is_candidate, int stride, long long *out_sum)
{
    if (n <= 0 || input == 0 || is_candidate == 0 || out_sum == 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    for (int i = 0; i < n; ++i) {
        is_candidate[i] = 1u;
    }
    if (n > 0) {
        is_candidate[0] = 0u;
    }
    if (n > 1) {
        is_candidate[1] = 0u;
    }

    for (int i = 2; i * i < n; ++i) {
        if (is_candidate[i]) {
            for (int j = i * i; j < n; j += i) {
                is_candidate[j] = 0u;
            }
        }
    }

    int count = (n - 1) / stride + 1;
    ptrdiff_t in_byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    ptrdiff_t cand_byte_stride = (ptrdiff_t)stride;

    size_t vl = __riscv_vsetvl_e32m1((size_t)count);
    size_t vlmax = vl;
    vint64m2_t vtotal = __riscv_vmv_v_x_i64m2(0, vlmax);
    vint32m1_t vsel = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int s = 0; s < count; s += (int)vl) {
        vl = __riscv_vsetvl_e32m1((size_t)(count - s));

        vint32m1_t vval = __riscv_vlse32_v_i32m1(input + (ptrdiff_t)s * (ptrdiff_t)stride, in_byte_stride, vl);
        vuint8mf4_t vcand = __riscv_vlse8_v_u8mf4(is_candidate + (ptrdiff_t)s * (ptrdiff_t)stride, cand_byte_stride, vl);

        vbool32_t m_cand = __riscv_vmsne_vx_u8mf4_b32(vcand, 0, vl);
        vsel = __riscv_vadd_vx_i32m1_m(m_cand, vsel, 1, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vs = __riscv_vadd_vx_u32m1(vid, (uint32_t)s, vl);
        vuint32m1_t vidx = __riscv_vmul_vx_u32m1(vs, (uint32_t)stride, vl);
        vuint32m1_t vweight_u = __riscv_vadd_vx_u32m1(vidx, 1u, vl);
        vint32m1_t vweight = __riscv_vreinterpret_v_u32m1_i32m1(vweight_u);

        vint64m2_t vprod = __riscv_vwmul_vv_i64m2(vval, vweight, vl);

        vint32m1_t vand1 = __riscv_vand_vx_i32m1(vval, 1, vl);
        vbool32_t m_even = __riscv_vmseq_vx_i32m1_b32(vand1, 0, vl);
        vint32m1_t vhalf = __riscv_vsra_vx_i32m1(vval, 1, vl);
        vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vneghalf = __riscv_vsub_vv_i32m1(vzero32, vhalf, vl);
        vint64m2_t vneghalf_w = __riscv_vwmul_vx_i64m2(vneghalf, 1, vl);
        vint64m2_t vone = __riscv_vmv_v_x_i64m2(1, vl);
        vint64m2_t vnon = __riscv_vmerge_vvm_i64m2(vone, vneghalf_w, m_even, vl);

        vint64m2_t vcontrib = __riscv_vmerge_vvm_i64m2(vnon, vprod, m_cand, vl);
        vtotal = __riscv_vadd_vv_i64m2(vtotal, vcontrib, vl);
    }

    vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vred64 = __riscv_vredsum_vs_i64m2_i64m1(vtotal, vzero64, vlmax);
    int64_t total_scalar = 0;
    __riscv_vse64_v_i64m1(&total_scalar, vred64, 1);

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred32 = __riscv_vredsum_vs_i32m1_i32m1(vsel, vzero, vlmax);
    int selected = __riscv_vmv_x_s_i32m1_i32(vred32);

    *out_sum = (long long)total_scalar;
    return selected;
}
