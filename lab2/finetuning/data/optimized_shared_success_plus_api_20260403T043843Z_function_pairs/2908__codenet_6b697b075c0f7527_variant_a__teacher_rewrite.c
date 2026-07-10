/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2908
 * Dataset record id: teacher::codenet_6b697b075c0f7527_variant_a::grounded_direct_v1
 * sample_id: codenet_6b697b075c0f7527_variant_a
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
long long prime_index_stride_reduce(const int *data, int length, int stride, unsigned char *table) {
    const unsigned char UNCHECKED = 0;
    const unsigned char PRIME = 1;
    const unsigned char COMPOSITE = 2;
    long long total = 0;
    int p;

    if (length <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < length; ++i) {
        table[i] = UNCHECKED;
    }
    if (length > 0) {
        table[0] = COMPOSITE;
    }
    if (length > 1) {
        table[1] = COMPOSITE;
    }

    p = 2;
    while (p < length) {
        table[p] = PRIME;
        for (int j = p + p; j < length; j += p) {
            table[j] = COMPOSITE;
        }
        ++p;
        while (p < length && table[p] != UNCHECKED) {
            ++p;
        }
    }

    for (int i = 0, idx = 0; i < length; ++i, idx += stride) {
        int v = data[idx];
        if (table[i] == PRIME) {
            total += (v >= 0) ? v : -v;
        } else if ((i & 1) == 0 && v > 0) {
            total -= v / 2;
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long prime_index_stride_reduce(const int *data, int length, int stride, unsigned char *table)
{
    const unsigned char UNCHECKED = 0;
    const unsigned char PRIME = 1;
    const unsigned char COMPOSITE = 2;
    int p;

    if (length <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < length; ++i) {
        table[i] = UNCHECKED;
    }
    if (length > 0) {
        table[0] = COMPOSITE;
    }
    if (length > 1) {
        table[1] = COMPOSITE;
    }

    p = 2;
    while (p < length) {
        table[p] = PRIME;
        for (int j = p + p; j < length; j += p) {
            table[j] = COMPOSITE;
        }
        ++p;
        while (p < length && table[p] != UNCHECKED) {
            ++p;
        }
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)length);
    vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);

    ptrdiff_t stride_bytes = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    for (int i = 0; i < length; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(length - i));

        vuint8mf4_t vtab = __riscv_vle8_v_u8mf4(table + i, vl);
        vbool32_t m_prime = __riscv_vmseq_vx_u8mf4_b32(vtab, PRIME, vl);

        const int *base = data + (ptrdiff_t)i * (ptrdiff_t)stride;
        vint32m1_t vdata = __riscv_vlse32_v_i32m1(base, stride_bytes, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vpos = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
        vuint32m1_t vpos_and1 = __riscv_vand_vx_u32m1(vpos, 1u, vl);
        vbool32_t m_even = __riscv_vmseq_vx_u32m1_b32(vpos_and1, 0u, vl);
        vbool32_t m_pos = __riscv_vmsgt_vx_i32m1_b32(vdata, 0, vl);
        vbool32_t m_even_pos = __riscv_vmand_mm_b32(m_even, m_pos, vl);
        vbool32_t m_even_pos_nonprime =
            __riscv_vmand_mm_b32(m_even_pos, __riscv_vmnot_m_b32(m_prime, vl), vl);

        vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(vdata, 0, vl);
        vint32m1_t vabs32 = __riscv_vmerge_vvm_i32m1(vdata, __riscv_vneg_v_i32m1(vdata, vl), m_neg, vl);
        vint64m2_t vabs64 = __riscv_vwadd_vx_i64m2(vabs32, 0, vl);

        vint32m1_t vhalf = __riscv_vsra_vx_i32m1(vdata, 1, vl);
        vint32m1_t vneg_half = __riscv_vneg_v_i32m1(vhalf, vl);
        vint64m2_t vneg64 = __riscv_vwadd_vx_i64m2(vneg_half, 0, vl);

        vint64m2_t vcontrib = __riscv_vmv_v_x_i64m2(0, vl);
        vcontrib = __riscv_vmerge_vvm_i64m2(vcontrib, vabs64, m_prime, vl);
        vcontrib = __riscv_vmerge_vvm_i64m2(vcontrib, vneg64, m_even_pos_nonprime, vl);

        vsum = __riscv_vadd_vv_i64m2(vsum, vcontrib, vl);
        i += (int)vl;
    }

    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vsum, vzero, vlmax);
    long long total = (long long)__riscv_vmv_x_s_i64m1_i64(vred);
    return total;
}
