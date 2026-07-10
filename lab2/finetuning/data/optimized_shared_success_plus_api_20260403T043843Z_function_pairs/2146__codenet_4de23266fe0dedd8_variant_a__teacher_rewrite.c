/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2146
 * Dataset record id: teacher::codenet_4de23266fe0dedd8_variant_a::grounded_direct_v1
 * sample_id: codenet_4de23266fe0dedd8_variant_a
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
int filter_stride_sum(const int *src, unsigned int n, unsigned int stride,
                      const int *keys, unsigned int key_count,
                      int *dst, int *matched_sum) {
    if (src == 0 || keys == 0 || dst == 0 || matched_sum == 0 || stride == 0) {
        return -1;
    }

    unsigned int write_pos = 0;
    int sum = 0;

    for (unsigned int i = 0; i < n; i += stride) {
        int v = *(src + i);
        int hit = 0;

        for (unsigned int k = 0; k < key_count; ++k) {
            if (v == keys[k]) {
                hit = 1;
                break;
            }
        }

        if (hit) {
            sum += v;
            dst[write_pos++] = v;
        } else if (v < 0) {
            dst[write_pos++] = -v;
        }
    }

    *matched_sum = sum;
    return (int)write_pos;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int filter_stride_sum(const int *src, unsigned int n, unsigned int stride, const int *keys, unsigned int key_count, int *dst, int *matched_sum)
{
    if (src == 0 || keys == 0 || dst == 0 || matched_sum == 0 || stride == 0) {
        return -1;
    }

    unsigned int count = n / stride + ((n % stride) != 0u ? 1u : 0u);
    if (count == 0) {
        *matched_sum = 0;
        return 0;
    }

    unsigned int write_pos = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint32m1_t vacc_sum = __riscv_vmv_v_x_i32m1(0, vlmax);

    unsigned int i = 0;
    while (i < count) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
        const int *base = src + (size_t)i * (size_t)stride;
        vint32m1_t vs = __riscv_vlse32_v_i32m1(base, byte_stride, vl);

        vbool32_t mask_hit = __riscv_vmsne_vv_i32m1_b32(vs, vs, vl);
        for (unsigned int k = 0; k < key_count; ++k) {
            vbool32_t mk = __riscv_vmseq_vx_i32m1_b32(vs, keys[k], vl);
            mask_hit = __riscv_vmor_mm_b32(mask_hit, mk, vl);
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vmatched = __riscv_vmerge_vvm_i32m1(vzero, vs, mask_hit, vl);
        vacc_sum = __riscv_vadd_vv_i32m1(vacc_sum, vmatched, vl);

        vbool32_t mask_neg = __riscv_vmslt_vx_i32m1_b32(vs, 0, vl);
        mask_neg = __riscv_vmand_mm_b32(mask_neg, __riscv_vmnot_m_b32(mask_hit, vl), vl);
        vbool32_t mask_out = __riscv_vmor_mm_b32(mask_hit, mask_neg, vl);

        vint32m1_t vneg = __riscv_vneg_v_i32m1(vs, vl);
        vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vs, vneg, mask_neg, vl);
        vint32m1_t vcomp = __riscv_vcompress_vm_i32m1(vout, mask_out, vl);

        size_t out_cnt = __riscv_vcpop_m_b32(mask_out, vl);
        if (out_cnt) {
            size_t out_vl = __riscv_vsetvl_e32m1(out_cnt);
            __riscv_vse32_v_i32m1(dst + write_pos, vcomp, out_vl);
            write_pos += (unsigned int)out_cnt;
        }

        i += (unsigned int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc_sum, vzero, vlmax);
    int sum = __riscv_vmv_x_s_i32m1_i32(vred);
    *matched_sum = sum;
    return (int)write_pos;
}
