/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4601
 * Dataset record id: teacher::codenet_b2357f2b0e4efec2_variant_a::grounded_direct_v1
 * sample_id: codenet_b2357f2b0e4efec2_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int reduce_triplet_stride_positive(const int *src, int n, int stride, int threshold, int *dst, int dst_cap) {
    if (src == 0 || dst == 0 || n <= 0 || stride <= 0 || dst_cap <= 0) {
        return 0;
    }

    int written = 0;
    for (int block = 0; block < n; block += 3) {
        int score = 0;
        const int *p = src + block * stride;

        for (int k = 0; k < 3 && block + k < n; ++k) {
            int v = *p;
            if (v > threshold) {
                score += (v - threshold);
            } else if (v < threshold) {
                score -= (threshold - v);
            }
            p += stride;
        }

        if (score > 0) {
            dst[written] = score;
            ++written;
            if (written >= dst_cap) {
                break;
            }
        }
    }

    return written;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_triplet_stride_positive(const int *src, int n, int stride, int threshold, int *dst, int dst_cap)
{
    if (src == 0 || dst == 0 || n <= 0 || stride <= 0 || dst_cap <= 0) {
        return 0;
    }

    int written = 0;
    int full_blocks = n / 3;
    int b = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)(3 * stride) * (ptrdiff_t)sizeof(int);

    while (b < full_blocks && written < dst_cap) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(full_blocks - b));
        const int *base = src + (b * 3) * stride;

        vint32m1_t v0 = __riscv_vlse32_v_i32m1((const int32_t *)base, byte_stride, vl);
        vint32m1_t v1 = __riscv_vlse32_v_i32m1((const int32_t *)(base + stride), byte_stride, vl);
        vint32m1_t v2 = __riscv_vlse32_v_i32m1((const int32_t *)(base + 2 * stride), byte_stride, vl);

        vint32m1_t d0 = __riscv_vsub_vx_i32m1(v0, threshold, vl);
        vint32m1_t d1 = __riscv_vsub_vx_i32m1(v1, threshold, vl);
        vint32m1_t d2 = __riscv_vsub_vx_i32m1(v2, threshold, vl);

        vint32m1_t s01 = __riscv_vadd_vv_i32m1(d0, d1, vl);
        vint32m1_t s = __riscv_vadd_vv_i32m1(s01, d2, vl);

        vbool32_t m_pos = __riscv_vmsgt_vx_i32m1_b32(s, 0, vl);
        size_t cnt = __riscv_vcpop_m_b32(m_pos, vl);

        if (cnt != 0) {
            vint32m1_t packed = __riscv_vcompress_vm_i32m1(s, m_pos, vl);
            size_t room = (size_t)(dst_cap - written);
            size_t store_cnt = cnt < room ? cnt : room;
            size_t vl_store = __riscv_vsetvl_e32m1(store_cnt);
            __riscv_vse32_v_i32m1((int32_t *)(dst + written), packed, vl_store);
            written += (int)store_cnt;
            if (store_cnt < cnt) {
                break;
            }
        }

        b += (int)vl;
    }

    for (int block = b * 3; block < n && written < dst_cap; block += 3) {
        int score = 0;
        const int *p = src + block * stride;

        for (int k = 0; k < 3 && block + k < n; ++k) {
            score += (*p - threshold);
            p += stride;
        }

        if (score > 0) {
            dst[written] = score;
            ++written;
        }
    }

    return written;
}
