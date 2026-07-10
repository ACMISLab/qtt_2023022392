/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5091
 * Dataset record id: teacher::codenet_c7bd30afbd004ff7_variant_a::grounded_direct_v1
 * sample_id: codenet_c7bd30afbd004ff7_variant_a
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
int reduce_with_stride_mask(const int *data, int n, int stride, unsigned char *used, int used_len, int bias)
{
    if (data == 0 || used == 0 || n <= 0 || used_len <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int total = 0;
    int marked = 0;

    for (int offset = 0; offset < stride && offset < n; ++offset) {
        for (int i = offset; i < n; i += stride) {
            int slot = (i / stride) % used_len;
            if (used[slot]) {
                total -= bias;
                continue;
            }

            int x = *(data + i);
            if (x > bias) {
                used[slot] = 1;
                ++marked;
                total += x - bias;
            } else if (((x + i) & 1) == 0) {
                total += x;
            } else {
                total -= x;
            }

            if (marked == used_len) {
                for (int k = 0; k < used_len; ++k) {
                    used[k] = 0;
                }
                marked = 0;
            }
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_with_stride_mask(const int *data, int n, int stride, unsigned char *used, int used_len, int bias)
{
    if (data == 0 || used == 0 || n <= 0 || used_len <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int marked = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    const int stride_parity = stride & 1;

    long long scalar_total = 0;
    size_t vlmax = 0;
    vint64m2_t vacc = __riscv_vundefined_i64m2();

    if (used_len > 1) {
        size_t hw_vlmax = __riscv_vsetvl_e32m1((size_t)-1);
        size_t cap = (size_t)(used_len - 1);
        vlmax = hw_vlmax < cap ? hw_vlmax : cap;
        if (vlmax > 0) {
            vacc = __riscv_vmv_v_x_i64m2(0, vlmax);
        }
    }

    for (int offset = 0; offset < stride && offset < n; ++offset) {
        int count = ((n - 1 - offset) / stride) + 1;
        for (int idx = 0; idx < count; ) {
            int slot_base = idx % used_len;

            if (vlmax > 0 && (count - idx) >= (int)vlmax && slot_base <= used_len - (int)vlmax &&
                marked <= used_len - (int)vlmax - 1) {
                size_t vl = vlmax;

                const int *p = data + offset + idx * stride;
                vint32m1_t vx = __riscv_vlse32_v_i32m1((const int32_t *)p, byte_stride, vl);

                vuint8mf4_t v_used = __riscv_vle8_v_u8mf4((const uint8_t *)(used + slot_base), vl);
                vbool32_t m_unused = __riscv_vmseq_vx_u8mf4_b32(v_used, 0, vl);
                vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(vx, bias, vl);
                vbool32_t m_newmark = __riscv_vmand_mm_b32(m_unused, m_gt, vl);
                vbool32_t m_unused_nomark = __riscv_vmand_mm_b32(m_unused, __riscv_vmnot_m_b32(m_gt, vl), vl);

                vbool32_t m_xodd =
                    __riscv_vmsne_vx_i32m1_b32(__riscv_vand_vx_i32m1(vx, 1, vl), 0, vl);

                int base_parity = (offset + idx * stride) & 1;
                vbool32_t m_even;
                if (stride_parity == 0) {
                    m_even = (base_parity == 0) ? __riscv_vmnot_m_b32(m_xodd, vl) : m_xodd;
                } else {
                    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                    vuint32m1_t vid_odd = __riscv_vand_vx_u32m1(vid, 1, vl);
                    vbool32_t m_laneodd = __riscv_vmsne_vx_u32m1_b32(vid_odd, 0, vl);
                    vbool32_t m_xor = __riscv_vmxor_mm_b32(m_xodd, m_laneodd, vl);
                    m_even = (base_parity == 0) ? __riscv_vmnot_m_b32(m_xor, vl) : m_xor;
                }

                vint32m1_t v_negx = __riscv_vneg_v_i32m1(vx, vl);
                vint32m1_t v_par = __riscv_vmerge_vvm_i32m1(v_negx, vx, m_even, vl);

                vint32m1_t v_contrib = __riscv_vmv_v_x_i32m1(-bias, vl);
                v_contrib = __riscv_vmerge_vvm_i32m1(v_contrib, v_par, m_unused_nomark, vl);
                v_contrib = __riscv_vmerge_vvm_i32m1(v_contrib, __riscv_vsub_vx_i32m1(vx, bias, vl), m_newmark, vl);

                vacc = __riscv_vadd_vv_i64m2(vacc, __riscv_vwadd_vx_i64m2(v_contrib, 0, vl), vl);

                vuint8mf4_t v_one = __riscv_vmv_v_x_u8mf4(1, vl);
                v_used = __riscv_vmerge_vvm_u8mf4(v_used, v_one, m_newmark, vl);
                __riscv_vse8_v_u8mf4((uint8_t *)(used + slot_base), v_used, vl);

                marked += (int)__riscv_vcpop_m_b32(m_newmark, vl);
                idx += (int)vl;
                continue;
            }

            int i = offset + idx * stride;
            if (used[slot_base]) {
                scalar_total -= (long long)bias;
                ++idx;
                continue;
            }

            int x = *(data + i);
            if (x > bias) {
                used[slot_base] = 1;
                ++marked;
                scalar_total += (long long)(x - bias);
            } else if (((x + i) & 1) == 0) {
                scalar_total += (long long)x;
            } else {
                scalar_total -= (long long)x;
            }

            if (marked == used_len) {
                for (int k = 0; k < used_len; ++k) {
                    used[k] = 0;
                }
                marked = 0;
            }

            ++idx;
        }
    }

    long long vec_total = 0;
    if (vlmax > 0) {
        vint64m1_t v0 = __riscv_vmv_v_x_i64m1(0, 1);
        vint64m1_t v_sum = __riscv_vredsum_vs_i64m2_i64m1(vacc, v0, vlmax);
        vec_total = (long long)__riscv_vmv_x_s_i64m1_i64(v_sum);
    }

    return (int)(scalar_total + vec_total);
}
