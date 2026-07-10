/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4867
 * Dataset record id: teacher::codenet_be966e2c6256722e_variant_a::grounded_direct_v1
 * sample_id: codenet_be966e2c6256722e_variant_a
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
int unpack_stride_clip_reduce(const unsigned long long *packed,
                              int packed_words,
                              unsigned char *dest,
                              int dest_len,
                              int stride,
                              unsigned char clip_limit,
                              unsigned long long *sum_out)
{
    if (!packed || !dest || !sum_out || packed_words <= 0 || dest_len <= 0 || stride <= 0) {
        return -1;
    }

    int total_bytes = packed_words * 8;
    unsigned long long sum = 0;
    int clipped_count = 0;

    for (int i = 0; i < dest_len; ++i) {
        int src_byte_index = (i * stride) % total_bytes;
        int word_index = src_byte_index >> 3;
        int bit_offset = (src_byte_index & 7) * 8;

        unsigned char value = (unsigned char)((packed[word_index] >> bit_offset) & 0xFFULL);

        if (value > clip_limit) {
            value = clip_limit;
            clipped_count++;
        }

        dest[i] = value;
        sum += (unsigned long long)value;
    }

    *sum_out = sum;
    return clipped_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int unpack_stride_clip_reduce(const unsigned long long *packed,
                              int packed_words,
                              unsigned char *dest,
                              int dest_len,
                              int stride,
                              unsigned char clip_limit,
                              unsigned long long *sum_out)
{
    if (!packed || !dest || !sum_out || packed_words <= 0 || dest_len <= 0 || stride <= 0) {
        return -1;
    }

    const uint8_t *pbytes = (const uint8_t *)packed;
    uint32_t total_bytes = (uint32_t)packed_words * 8u;
    uint32_t ustride = (uint32_t)stride;
    uint8_t lim = (uint8_t)clip_limit;

    size_t vl = __riscv_vsetvl_e8m1((size_t)dest_len);
    vuint32m4_t vid = __riscv_vid_v_u32m4(vl);
    vuint32m4_t vstride = __riscv_vmul_vx_u32m4(vid, ustride, vl);

    vuint64m8_t vsum = __riscv_vmv_v_x_u64m8(0, vl);
    vuint64m8_t vclipcount = __riscv_vmv_v_x_u64m8(0, vl);

    uint32_t base = 0;
    for (int i = 0; i < dest_len; i += (int)vl) {
        uint32_t remaining = (uint32_t)(dest_len - i);
        vbool8_t m_tail = __riscv_vmsltu_vx_u32m4_b8(vid, remaining, vl);

        vuint32m4_t vind = __riscv_vadd_vx_u32m4(vstride, base, vl);
        vind = __riscv_vremu_vx_u32m4(vind, total_bytes, vl);

        vuint8m1_t v = __riscv_vluxei32_v_u8m1(pbytes, vind, vl);
        vbool8_t m_clip = __riscv_vmsgtu_vx_u8m1_b8(v, lim, vl);
        vuint8m1_t vclip = __riscv_vminu_vx_u8m1(v, lim, vl);

        __riscv_vse8_v_u8m1_m(m_tail, dest + i, vclip, vl);

        vuint16m2_t v16 = __riscv_vzext_vf2_u16m2(vclip, vl);
        vuint32m4_t v32 = __riscv_vzext_vf2_u32m4(v16, vl);
        vuint64m8_t v64 = __riscv_vzext_vf2_u64m8(v32, vl);
        vsum = __riscv_vadd_vv_u64m8_m(m_tail, vsum, v64, vl);

        vbool8_t m_clip_valid = __riscv_vmand_mm_b8(m_clip, m_tail, vl);
        vclipcount = __riscv_vadd_vx_u64m8_m(m_clip_valid, vclipcount, 1, vl);

        uint64_t next = (uint64_t)base + (uint64_t)ustride * (uint64_t)vl;
        base = (uint32_t)(next % (uint64_t)total_bytes);
    }

    size_t rvl = vl;
    vuint64m8_t red_sum = vsum;
    while (rvl > 1) {
        size_t half = rvl >> 1;
        size_t new_vl = rvl - half;
        vuint64m8_t high = __riscv_vslidedown_vx_u64m8(red_sum, half, rvl);
        red_sum = __riscv_vadd_vv_u64m8(red_sum, high, new_vl);
        rvl = new_vl;
    }
    unsigned long long sum = 0;
    __riscv_vse64_v_u64m8((uint64_t *)&sum, red_sum, 1);

    rvl = vl;
    vuint64m8_t red_cnt = vclipcount;
    while (rvl > 1) {
        size_t half = rvl >> 1;
        size_t new_vl = rvl - half;
        vuint64m8_t high = __riscv_vslidedown_vx_u64m8(red_cnt, half, rvl);
        red_cnt = __riscv_vadd_vv_u64m8(red_cnt, high, new_vl);
        rvl = new_vl;
    }
    unsigned long long clipped64 = 0;
    __riscv_vse64_v_u64m8((uint64_t *)&clipped64, red_cnt, 1);

    *sum_out = sum;
    return (int)clipped64;
}
