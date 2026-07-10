/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3740
 * Dataset record id: teacher::codenet_8ffba4cac030afae_variant_a::grounded_direct_v1
 * sample_id: codenet_8ffba4cac030afae_variant_a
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
int sample_compact_and_reduce(const int *input, int length, int stride, int *output, int *accum)
{
    if (accum == 0) {
        return 0;
    }
    *accum = 0;
    if (input == 0 || output == 0 || length <= 0) {
        return 0;
    }

    if (stride <= 0) {
        stride = 1;
    }

    int write_pos = 0;
    int running = 0;
    int has_last = 0;
    int last = 0;

    for (int i = 0; i < length; i += stride) {
        int v = *(input + i);

        if (!has_last || v != last) {
            output[write_pos] = v;
            write_pos++;
            running += v;
            last = v;
            has_last = 1;
        } else {
            if ((v & 1) == 0) {
                running -= v / 2;
            } else {
                running -= v;
            }
        }

        if (v < 0) {
            running += i + 1;
        }
    }

    *accum = running;
    return write_pos;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sample_compact_and_reduce(const int *input, int length, int stride, int *output, int *accum)
{
    if (accum == 0) {
        return 0;
    }
    *accum = 0;
    if (input == 0 || output == 0 || length <= 0) {
        return 0;
    }

    if (stride <= 0) {
        stride = 1;
    }

    int count = (length + stride - 1) / stride;
    if (count <= 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    int write_pos = 0;
    int running0 = 0;
    int last = 0;

    {
        int v0 = input[0];
        output[0] = v0;
        write_pos = 1;
        running0 = v0;
        last = v0;
        if (v0 < 0) {
            running0 += 1;
        }
    }

    int processed = 1;
    if (processed < count) {
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)(count - processed));
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        while (processed < count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - processed));

            const int32_t *base = (const int32_t *)(input + (ptrdiff_t)processed * (ptrdiff_t)stride);
            vint32m1_t vv = __riscv_vlse32_v_i32m1(base, byte_stride, vl);

            vint32m1_t vprev = __riscv_vslide1up_vx_i32m1(vv, last, vl);
            vbool32_t m_unique = __riscv_vmsne_vv_i32m1_b32(vv, vprev, vl);

            size_t k = __riscv_vcpop_m_b32(m_unique, vl);
            if (k != 0) {
                vint32m1_t packed = __riscv_vcompress_vm_i32m1(vv, m_unique, vl);
                __riscv_vse32_v_i32m1((int32_t *)(output + write_pos), packed, k);
                write_pos += (int)k;
            }

            vbool32_t m_dup = __riscv_vmseq_vv_i32m1_b32(vv, vprev, vl);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

            vint32m1_t vhalf = __riscv_vsra_vx_i32m1(vv, 1, vl);
            vint32m1_t vneg = __riscv_vsub_vv_i32m1(vzero, vv, vl);
            vint32m1_t vneg_half = __riscv_vsub_vv_i32m1(vzero, vhalf, vl);

            vint32m1_t vlsb = __riscv_vand_vx_i32m1(vv, 1, vl);
            vbool32_t m_even = __riscv_vmseq_vx_i32m1_b32(vlsb, 0, vl);
            vbool32_t m_even_dup = __riscv_vmand_mm_b32(m_dup, m_even, vl);

            vint32m1_t vdup_delta = __riscv_vmerge_vvm_i32m1(vneg, vneg_half, m_even_dup, vl);
            vint32m1_t vdelta = __riscv_vmerge_vvm_i32m1(vv, vdup_delta, m_dup, vl);

            vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(vv, 0, vl);
            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vp = __riscv_vadd_vx_u32m1(vid, (uint32_t)processed, vl);
            vuint32m1_t vi = __riscv_vmul_vx_u32m1(vp, (uint32_t)stride, vl);
            vi = __riscv_vadd_vx_u32m1(vi, 1u, vl);

            vint32m1_t vi_s = __riscv_vreinterpret_v_u32m1_i32m1(vi);
            vint32m1_t vadd = __riscv_vmerge_vvm_i32m1(vzero, vi_s, m_neg, vl);
            vdelta = __riscv_vadd_vv_i32m1(vdelta, vadd, vl);

            vacc = __riscv_vadd_vv_i32m1(vacc, vdelta, vl);

            vint32m1_t vlastv = __riscv_vslidedown_vx_i32m1(vv, (long)(vl - 1), vl);
            last = __riscv_vmv_x_s_i32m1_i32(vlastv);

            processed += (int)vl;
        }

        vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
        int running1 = __riscv_vmv_x_s_i32m1_i32(vsum);
        running0 += running1;
    }

    *accum = running0;
    return write_pos;
}
