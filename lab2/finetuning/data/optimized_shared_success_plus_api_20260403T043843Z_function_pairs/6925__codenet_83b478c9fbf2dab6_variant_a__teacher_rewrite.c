/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6925
 * Dataset record id: teacher::codenet_83b478c9fbf2dab6_variant_a::grounded_direct_v1
 * sample_id: codenet_83b478c9fbf2dab6_variant_a
 * split: val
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
int select_strided_masked_sum(const unsigned short *masks,
                              const int *values,
                              int length,
                              int stride,
                              int required_bits,
                              int required_index_sum,
                              int *selected_pos,
                              int selected_cap,
                              long long *selected_value_sum) {
    if (length <= 0 || stride <= 0 || masks == 0 || values == 0) {
        if (selected_value_sum) {
            *selected_value_sum = 0;
        }
        return 0;
    }

    int hits = 0;
    long long total = 0;

    for (int i = 0; i < length; i += stride) {
        unsigned short mask = *(masks + i);
        int bits = 0;
        int idx_sum = 0;

        for (int b = 0; b < 10; ++b) {
            if (mask & (unsigned short)(1u << b)) {
                ++bits;
                idx_sum += b;
            }
        }

        if (bits == required_bits && idx_sum == required_index_sum) {
            total += (long long)*(values + i);
            if (selected_pos != 0 && hits < selected_cap) {
                selected_pos[hits] = i;
            }
            ++hits;
        }
    }

    if (selected_value_sum) {
        *selected_value_sum = total;
    }
    return hits;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int select_strided_masked_sum(const unsigned short *masks,
                              const int *values,
                              int length,
                              int stride,
                              int required_bits,
                              int required_index_sum,
                              int *selected_pos,
                              int selected_cap,
                              long long *selected_value_sum)
{
    if (length <= 0 || stride <= 0 || masks == 0 || values == 0) {
        if (selected_value_sum) {
            *selected_value_sum = 0;
        }
        return 0;
    }

    int hits = 0;
    long long total = 0;

    if (stride != 1) {
        for (int i = 0; i < length; i += stride) {
            unsigned short mask = *(masks + i);
            int bits = 0;
            int idx_sum = 0;

            for (int b = 0; b < 10; ++b) {
                if (mask & (unsigned short)(1u << b)) {
                    ++bits;
                    idx_sum += b;
                }
            }

            if (bits == required_bits && idx_sum == required_index_sum) {
                total += (long long)*(values + i);
                if (selected_pos != 0 && hits < selected_cap) {
                    selected_pos[hits] = i;
                }
                ++hits;
            }
        }

        if (selected_value_sum) {
            *selected_value_sum = total;
        }
        return hits;
    }

    size_t n = (size_t)length;
    size_t vl = __riscv_vsetvl_e32m2(n);

    vint64m4_t vsum = __riscv_vmv_v_x_i64m4(0, vl);

    size_t i = 0;
    for (; i + vl <= n; i += vl) {
        vuint16m1_t m16 = __riscv_vle16_v_u16m1((const uint16_t *)(masks + i), vl);
        vuint32m2_t m32 = __riscv_vzext_vf2_u32m2(m16, vl);
        m32 = __riscv_vand_vx_u32m2(m32, 0x3ffu, vl);

        vuint32m2_t x = m32;
        vuint32m2_t t = __riscv_vand_vx_u32m2(__riscv_vsrl_vx_u32m2(x, 1, vl), 0x55555555u, vl);
        x = __riscv_vsub_vv_u32m2(x, t, vl);
        t = __riscv_vand_vx_u32m2(x, 0x33333333u, vl);
        vuint32m2_t u = __riscv_vand_vx_u32m2(__riscv_vsrl_vx_u32m2(x, 2, vl), 0x33333333u, vl);
        x = __riscv_vadd_vv_u32m2(t, u, vl);
        x = __riscv_vand_vx_u32m2(__riscv_vadd_vv_u32m2(x, __riscv_vsrl_vx_u32m2(x, 4, vl), vl), 0x0f0f0f0fu, vl);
        x = __riscv_vadd_vv_u32m2(x, __riscv_vsrl_vx_u32m2(x, 8, vl), vl);
        x = __riscv_vadd_vv_u32m2(x, __riscv_vsrl_vx_u32m2(x, 16, vl), vl);
        vuint32m2_t bits = __riscv_vand_vx_u32m2(x, 0x3fu, vl);

        vuint32m2_t idx_sum = __riscv_vmv_v_x_u32m2(0, vl);
        for (int b = 0; b < 10; ++b) {
            vuint32m2_t bit = __riscv_vand_vx_u32m2(__riscv_vsrl_vx_u32m2(m32, (unsigned)b, vl), 1u, vl);
            if (b) {
                bit = __riscv_vmul_vx_u32m2(bit, (uint32_t)b, vl);
            }
            idx_sum = __riscv_vadd_vv_u32m2(idx_sum, bit, vl);
        }

        vbool16_t m_bits = __riscv_vmseq_vx_u32m2_b16(bits, (uint32_t)required_bits, vl);
        vbool16_t m_idx = __riscv_vmseq_vx_u32m2_b16(idx_sum, (uint32_t)required_index_sum, vl);
        vbool16_t sel = __riscv_vmand_mm_b16(m_bits, m_idx, vl);

        size_t cnt = __riscv_vcpop_m_b16(sel, vl);
        if (cnt) {
            if (selected_pos != 0 && hits < selected_cap) {
                size_t can = (size_t)(selected_cap - hits);
                if (can > cnt) {
                    can = cnt;
                }
                if (can) {
                    vuint32m2_t vid = __riscv_vid_v_u32m2(vl);
                    vid = __riscv_vadd_vx_u32m2(vid, (uint32_t)i, vl);
                    vuint32m2_t packed_i = __riscv_vcompress_vm_u32m2(vid, sel, vl);
                    size_t out_vl = __riscv_vsetvl_e32m2(can);
                    __riscv_vse32_v_u32m2((uint32_t *)(selected_pos + hits), packed_i, out_vl);
                }
            }

            vint32m2_t zeros32 = __riscv_vmv_v_x_i32m2(0, vl);
            vint32m2_t vals_all = __riscv_vle32_v_i32m2((const int32_t *)(values + i), vl);
            vint32m2_t vals = __riscv_vmerge_vvm_i32m2(zeros32, vals_all, sel, vl);
            vint64m4_t w = __riscv_vsext_vf2_i64m4(vals, vl);
            vsum = __riscv_vadd_vv_i64m4(vsum, w, vl);
        }

        hits += (int)cnt;
    }

    for (; i < n; ++i) {
        unsigned short mask = masks[i];
        int bits_s = 0;
        int idx_sum_s = 0;
        for (int b = 0; b < 10; ++b) {
            if (mask & (unsigned short)(1u << b)) {
                ++bits_s;
                idx_sum_s += b;
            }
        }
        if (bits_s == required_bits && idx_sum_s == required_index_sum) {
            total += (long long)values[i];
            if (selected_pos != 0 && hits < selected_cap) {
                selected_pos[hits] = (int)i;
            }
            ++hits;
        }
    }

    {
        vint64m1_t z = __riscv_vmv_v_x_i64m1(0, 1);
        vint64m1_t r = __riscv_vredsum_vs_i64m4_i64m1(vsum, z, vl);
        total += (long long)__riscv_vmv_x_s_i64m1_i64(r);
    }

    if (selected_value_sum) {
        *selected_value_sum = total;
    }
    return hits;
}
