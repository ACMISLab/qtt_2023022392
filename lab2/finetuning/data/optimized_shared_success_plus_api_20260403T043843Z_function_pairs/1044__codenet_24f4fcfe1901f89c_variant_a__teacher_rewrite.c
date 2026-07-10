/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1044
 * Dataset record id: teacher::codenet_24f4fcfe1901f89c_variant_a::grounded_direct_v1
 * sample_id: codenet_24f4fcfe1901f89c_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int square_gate_strided_reduce(const int *input, int length, int stride, int gate, int *output, int *reduced_sum) {
    if (!input || !output || !reduced_sum || length < 0 || stride <= 0) {
        return -1;
    }

    int sum = 0;
    int out_count = 0;

    for (int i = 0; i < length; ++i) {
        const int *src = input + i * stride;
        int v = *src;
        int sq = v * v;

        if (sq >= gate) {
            int adjusted = sq - gate;
            output[out_count] = adjusted;
            sum += adjusted;
            ++out_count;
        } else if ((i & 1) == 0) {
            output[out_count] = 0;
            ++out_count;
        }
    }

    *reduced_sum = sum;
    return out_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int square_gate_strided_reduce(const int *input, int length, int stride, int gate, int *output, int *reduced_sum)
{
    if (!input || !output || !reduced_sum || length < 0 || stride <= 0) {
        return -1;
    }

    int out_count = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)length);
    vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);

    for (int i = 0; i < length; i += (int)vlmax) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(length - i));
        const int *base = input + (ptrdiff_t)i * (ptrdiff_t)stride;
        vint32m1_t vin = __riscv_vlse32_v_i32m1((const int32_t *)base, byte_stride, vl);

        vint32m1_t vsq = __riscv_vmul_vv_i32m1(vin, vin, vl);
        vbool32_t mgate = __riscv_vmsge_vx_i32m1_b32(vsq, gate, vl);
        vint32m1_t vadj = __riscv_vsub_vx_i32m1(vsq, gate, vl);

        vint64m2_t vadj64 = __riscv_vsext_vf2_i64m2(vadj, vl);
        vsum = __riscv_vadd_vv_i64m2_m(mgate, vsum, vadj64, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t lane_parity = __riscv_vand_vx_u32m1(vid, 1, vl);
        vbool32_t mlane_even = __riscv_vmseq_vx_u32m1_b32(lane_parity, 0, vl);
        vbool32_t meven = (i & 1) ? __riscv_vmnot_m_b32(mlane_even, vl) : mlane_even;
        vbool32_t mkeep = __riscv_vmor_mm_b32(mgate, meven, vl);

        vint32m1_t vout = __riscv_vmv_v_x_i32m1(0, vl);
        vout = __riscv_vadd_vv_i32m1_m(mgate, vout, vadj, vl);

        vint32m1_t vcomp = __riscv_vcompress_vm_i32m1(vout, mkeep, vl);
        size_t kept = __riscv_vcpop_m_b32(mkeep, vl);
        if (kept) {
            size_t vl_store = __riscv_vsetvl_e32m1(kept);
            __riscv_vse32_v_i32m1((int32_t *)(output + out_count), vcomp, vl_store);
            out_count += (int)kept;
        }
    }

    size_t one = __riscv_vsetvl_e64m1(1);
    vint64m1_t vinit = __riscv_vmv_v_x_i64m1(0, one);
    size_t vl = __riscv_vsetvl_e64m2(vlmax);
    vint64m1_t vres = __riscv_vredsum_vs_i64m2_i64m1(vsum, vinit, vl);
    long long sum;
    __riscv_vse64_v_i64m1((int64_t *)&sum, vres, one);
    *reduced_sum = (int)sum;
    return out_count;
}
