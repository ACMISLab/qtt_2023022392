/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5616
 * Dataset record id: teacher::codenet_e28f5a68d715273c_variant_a::grounded_direct_v1
 * sample_id: codenet_e28f5a68d715273c_variant_a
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
int reduce_strided_bitmix(const unsigned int *src, int n, int stride, int min_bits, int *tagged, int tagged_cap) {
    int i = 0;
    int tagged_count = 0;
    int total = 0;
    if (src == 0 || tagged == 0 || n <= 0 || stride <= 0 || tagged_cap <= 0) {
        return 0;
    }

    while (i < n) {
        unsigned int v = *(src + i * stride);
        unsigned int t = v ^ (v >> 1);
        int bits = 0;

        while (t != 0u) {
            bits += (int)(t & 1u);
            t >>= 1;
        }

        if (bits >= min_bits) {
            if (tagged_count < tagged_cap) {
                tagged[tagged_count] = (int)v;
                tagged_count++;
            }
            total += bits;
        } else {
            total -= (min_bits - bits);
        }

        i++;
    }

    return total + tagged_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_strided_bitmix(const unsigned int *src, int n, int stride, int min_bits, int *tagged, int tagged_cap)
{
    int tagged_count = 0;

    if (src == 0 || tagged == 0 || n <= 0 || stride <= 0 || tagged_cap <= 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(unsigned int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vuint32m1_t vidx = __riscv_vid_v_u32m1(vlmax);
    vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0, vlmax);
    vuint32m1_t vone = __riscv_vmv_v_x_u32m1(1, vlmax);

    vuint32m1_t vsum_bits = vzero;
    vuint32m1_t vcount_low = vzero;

    for (int i = 0; i < n; i += (int)vlmax) {
        int rem = n - i;
        vbool32_t mvalid = __riscv_vmsltu_vx_u32m1_b32(vidx, (uint32_t)rem, vlmax);

        const uint32_t *base = (const uint32_t *)(src + (ptrdiff_t)i * (ptrdiff_t)stride);
        vuint32m1_t v = __riscv_vlse32_v_u32m1_m(mvalid, base, byte_stride, vlmax);

        vuint32m1_t x = __riscv_vxor_vv_u32m1(v, __riscv_vsrl_vx_u32m1(v, 1, vlmax), vlmax);

        vuint32m1_t tmp = __riscv_vand_vx_u32m1(__riscv_vsrl_vx_u32m1(x, 1, vlmax), 0x55555555u, vlmax);
        x = __riscv_vsub_vv_u32m1(x, tmp, vlmax);

        vuint32m1_t lo = __riscv_vand_vx_u32m1(x, 0x33333333u, vlmax);
        vuint32m1_t hi = __riscv_vand_vx_u32m1(__riscv_vsrl_vx_u32m1(x, 2, vlmax), 0x33333333u, vlmax);
        x = __riscv_vadd_vv_u32m1(lo, hi, vlmax);

        x = __riscv_vand_vx_u32m1(__riscv_vadd_vv_u32m1(x, __riscv_vsrl_vx_u32m1(x, 4, vlmax), vlmax), 0x0F0F0F0Fu, vlmax);
        x = __riscv_vadd_vv_u32m1(x, __riscv_vsrl_vx_u32m1(x, 8, vlmax), vlmax);
        x = __riscv_vadd_vv_u32m1(x, __riscv_vsrl_vx_u32m1(x, 16, vlmax), vlmax);

        vuint32m1_t bits_u = __riscv_vand_vx_u32m1(x, 0x3Fu, vlmax);
        bits_u = __riscv_vmerge_vvm_u32m1(vzero, bits_u, mvalid, vlmax);
        vsum_bits = __riscv_vadd_vv_u32m1(vsum_bits, bits_u, vlmax);

        vint32m1_t bits_i = __riscv_vreinterpret_v_u32m1_i32m1(bits_u);
        vbool32_t mlow = __riscv_vmslt_vx_i32m1_b32(bits_i, min_bits, vlmax);
        mlow = __riscv_vmand_mm_b32(mlow, mvalid, vlmax);
        vuint32m1_t vlow = __riscv_vmerge_vvm_u32m1(vzero, vone, mlow, vlmax);
        vcount_low = __riscv_vadd_vv_u32m1(vcount_low, vlow, vlmax);

        if (tagged_count < tagged_cap) {
            vbool32_t mhigh = __riscv_vmsge_vx_i32m1_b32(bits_i, min_bits, vlmax);
            mhigh = __riscv_vmand_mm_b32(mhigh, mvalid, vlmax);

            size_t pop = __riscv_vcpop_m_b32(mhigh, vlmax);
            int cap_left = tagged_cap - tagged_count;
            size_t k = pop;
            if (k > (size_t)cap_left) {
                k = (size_t)cap_left;
            }

            if (k != 0) {
                if (k != pop) {
                    vuint32m1_t vio = __riscv_viota_m_u32m1(mhigh, vlmax);
                    vbool32_t mfirstk = __riscv_vmsltu_vx_u32m1_b32(vio, (uint32_t)k, vlmax);
                    mhigh = __riscv_vmand_mm_b32(mhigh, mfirstk, vlmax);
                }

                vuint32m1_t vpack = __riscv_vcompress_vm_u32m1(v, mhigh, vlmax);
                __riscv_vse32_v_u32m1((uint32_t *)(tagged + tagged_count), vpack, k);
                tagged_count += (int)k;
            }
        }
    }

    vuint32m1_t sum_red = __riscv_vredsum_vs_u32m1_u32m1(vsum_bits, vzero, vlmax);
    vuint32m1_t low_red = __riscv_vredsum_vs_u32m1_u32m1(vcount_low, vzero, vlmax);

    uint32_t sum_buf[1];
    uint32_t low_buf[1];
    __riscv_vse32_v_u32m1(sum_buf, sum_red, 1);
    __riscv_vse32_v_u32m1(low_buf, low_red, 1);

    int64_t total64 = (int64_t)sum_buf[0] - (int64_t)min_bits * (int64_t)low_buf[0];
    int total = (int)total64;
    return total + tagged_count;
}
