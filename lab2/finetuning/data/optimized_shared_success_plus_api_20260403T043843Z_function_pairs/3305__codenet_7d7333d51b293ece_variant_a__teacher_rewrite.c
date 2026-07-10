/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3305
 * Dataset record id: teacher::codenet_7d7333d51b293ece_variant_a::grounded_direct_v1
 * sample_id: codenet_7d7333d51b293ece_variant_a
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
int scan_and_pack_weighted(const int *signal, const int *reference, int *packed, int length, int stride, int penalty)
{
    if (length <= 0 || stride <= 0) {
        return 0;
    }

    int out_idx = 0;
    int checksum = 0;

    for (int i = 0; i < length; i += stride) {
        int diff = *(signal + i) - *(reference + i);
        if (diff > 0) {
            int value = diff + penalty;
            *(packed + out_idx) = value;
            checksum += value;
            out_idx++;
        } else if (diff == 0) {
            *(packed + out_idx) = 0;
            out_idx++;
        }
    }

    return checksum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int scan_and_pack_weighted(const int *signal, const int *reference, int *packed, int length, int stride, int penalty)
{
    if (length <= 0 || stride <= 0) {
        return 0;
    }

    int out_idx = 0;
    int count = ((length - 1) / stride) + 1;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vl = __riscv_vsetvl_e32m1((size_t)count);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vacc = vzero;

    int i = 0;
    for (; i + (int)vl <= count; i += (int)vl) {
        const int32_t *sig_base = (const int32_t *)(signal + (ptrdiff_t)i * (ptrdiff_t)stride);
        const int32_t *ref_base = (const int32_t *)(reference + (ptrdiff_t)i * (ptrdiff_t)stride);

        const vint32m1_t vs = __riscv_vlse32_v_i32m1(sig_base, byte_stride, vl);
        const vint32m1_t vr = __riscv_vlse32_v_i32m1(ref_base, byte_stride, vl);
        const vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vs, vr, vl);

        const vbool32_t m_gt0 = __riscv_vmsgt_vx_i32m1_b32(vdiff, 0, vl);
        const vbool32_t m_eq0 = __riscv_vmseq_vx_i32m1_b32(vdiff, 0, vl);
        const vbool32_t m_ge0 = __riscv_vmor_mm_b32(m_gt0, m_eq0, vl);

        const vint32m1_t vdiff_pen = __riscv_vadd_vx_i32m1(vdiff, penalty, vl);
        const vint32m1_t vval = __riscv_vmerge_vvm_i32m1(vzero, vdiff_pen, m_gt0, vl);

        const size_t cnt = __riscv_vcpop_m_b32(m_ge0, vl);
        if (cnt) {
            const vint32m1_t vpacked = __riscv_vcompress_vm_i32m1(vval, m_ge0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(packed + out_idx), vpacked, cnt);
            out_idx += (int)cnt;
        }

        vacc = __riscv_vadd_vv_i32m1(vacc, vval, vl);
    }

    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
    int checksum = __riscv_vmv_x_s_i32m1_i32(vsum);

    for (; i < count; ++i) {
        int diff = signal[(ptrdiff_t)i * stride] - reference[(ptrdiff_t)i * stride];
        if (diff > 0) {
            int value = diff + penalty;
            packed[out_idx++] = value;
            checksum += value;
        } else if (diff == 0) {
            packed[out_idx++] = 0;
        }
    }

    return checksum;
}
