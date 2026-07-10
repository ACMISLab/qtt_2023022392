/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4169
 * Dataset record id: teacher::codenet_a01f22b605002bef_variant_a::grounded_direct_v1
 * sample_id: codenet_a01f22b605002bef_variant_a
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
int build_stride_prime_prefix(int n, int stride, unsigned char *composite, int *prefix_scores) {
    if (n < 2 || stride <= 0 || composite == 0 || prefix_scores == 0) {
        return 0;
    }

    int half = n / 2;
    for (int i = 0; i <= half; ++i) {
        composite[i] = 0;
    }

    for (int i = 1; (long long)(2 * i + 1) * (2 * i + 1) <= n; ++i) {
        if (composite[i] == 0) {
            int p = 2 * i + 1;
            int start = (p * p - 1) / 2;
            for (int j = start; j <= half; j += p) {
                composite[j] = 1;
            }
        }
    }

    int running = 0;
    int out = 0;
    for (int x = 2; x <= n; x += stride) {
        int prime_flag;
        if (x == 2) {
            prime_flag = 1;
        } else if ((x & 1) == 0) {
            prime_flag = 0;
        } else {
            prime_flag = (composite[(x - 1) / 2] == 0);
        }

        if (prime_flag) {
            running += x;
        } else {
            running -= (x & 15);
        }

        prefix_scores[out] = running;
        ++out;
    }

    return out;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_stride_prime_prefix(int n, int stride, unsigned char *composite, int *prefix_scores)
{
    if (n < 2 || stride <= 0 || composite == 0 || prefix_scores == 0) {
        return 0;
    }

    int half = n / 2;
    for (int i = 0; i <= half; ++i) {
        composite[i] = 0;
    }

    for (int i = 1; (long long)(2 * i + 1) * (2 * i + 1) <= n; ++i) {
        if (composite[i] == 0) {
            int p = 2 * i + 1;
            int start = (p * p - 1) / 2;
            for (int j = start; j <= half; j += p) {
                composite[j] = 1;
            }
        }
    }

    int running = 0;
    int out = 0;
    int total = ((n - 2) / stride) + 1;
    int x = 2;

    while (out < total) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - out));
        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vxi = __riscv_vadd_vx_u32m1(__riscv_vmul_vx_u32m1(vid, (uint32_t)stride, vl), (uint32_t)x, vl);

        vbool32_t meq2 = __riscv_vmseq_vx_u32m1_b32(vxi, 2u, vl);
        vbool32_t meven = __riscv_vmseq_vx_u32m1_b32(__riscv_vand_vx_u32m1(vxi, 1u, vl), 0u, vl);

        vuint32m1_t vidx = __riscv_vsrl_vx_u32m1(__riscv_vsub_vx_u32m1(vxi, 1u, vl), 1u, vl);
        vuint8mf4_t vcomp = __riscv_vluxei32_v_u8mf4((const uint8_t *)composite, vidx, vl);
        vbool32_t mcomp0 = __riscv_vmseq_vx_u8mf4_b32(vcomp, 0u, vl);

        vbool32_t modd = __riscv_vmnot_m_b32(meven, vl);
        vbool32_t modd_comp0 = __riscv_vmand_mm_b32(modd, mcomp0, vl);
        vbool32_t mprime = __riscv_vmor_mm_b32(meq2, modd_comp0, vl);

        vuint32m1_t vneg = __riscv_vrsub_vx_u32m1(__riscv_vand_vx_u32m1(vxi, 15u, vl), 0u, vl);
        vuint32m1_t vdelta = __riscv_vmerge_vvm_u32m1(vneg, vxi, mprime, vl);

        vuint32m1_t vprefix = vdelta;
        vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0u, vl);
        for (size_t off = 1; off < vl; off <<= 1) {
            vuint32m1_t vshift = __riscv_vslideup_vx_u32m1(vzero, vprefix, off, vl);
            vprefix = __riscv_vadd_vv_u32m1(vprefix, vshift, vl);
        }

        vuint32m1_t vscore = __riscv_vadd_vx_u32m1(vprefix, (uint32_t)running, vl);
        __riscv_vse32_v_u32m1((uint32_t *)(prefix_scores + out), vscore, vl);

        vuint32m1_t vlast = __riscv_vslidedown_vx_u32m1(vprefix, (size_t)(vl - 1), vl);
        uint32_t carry_u = __riscv_vmv_x_s_u32m1_u32(vlast);
        running += (int32_t)carry_u;

        out += (int)vl;
        x += (int)vl * stride;
    }

    return out;
}
