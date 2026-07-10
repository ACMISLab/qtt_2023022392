/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4846
 * Dataset record id: teacher::codenet_bdc47ac69b13d3cd_variant_a::grounded_direct_v1
 * sample_id: codenet_bdc47ac69b13d3cd_variant_a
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
unsigned long long build_stride_state(const unsigned long long *src, int n, int stride, const unsigned long long *h, const unsigned long long *iv, const unsigned long long *t, unsigned long long *state_out)
{
    unsigned long long v[16];
    unsigned long long acc = 0ULL;
    int i;

    if (stride < 1) {
        stride = 1;
    }

    for (i = 0; i < 8; ++i) {
        v[i] = h[i] ^ (0x9e3779b97f4a7c15ULL + (unsigned long long)i * 0x100000001b3ULL);
    }
    for (; i < 16; ++i) {
        v[i] = iv[(i * 5 + 1) & 7] + (unsigned long long)(i * 17);
    }

    v[12] ^= t[0] + (unsigned long long)n;
    v[13] ^= t[1];

    for (i = 0; i < n; ++i) {
        unsigned long long x = src[(long long)i * stride];
        int lane = (i * 3) & 15;
        unsigned long long mix = v[(lane + 5) & 15] ^ v[(lane + 11) & 15];

        if ((x & 1ULL) != 0ULL) {
            v[lane] += (x ^ mix) + (unsigned long long)i;
        } else {
            v[lane] ^= (x + mix) ^ ((unsigned long long)i << (lane & 7));
        }

        if ((i & 3) == 3) {
            v[(lane + 1) & 15] ^= (v[lane] >> 1);
        }

        acc += v[lane] ^ (x >> ((lane & 7) + 1));
    }

    for (i = 0; i < 16; ++i) {
        state_out[i] = v[i];
        acc ^= v[i] + (acc << 1);
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
unsigned long long build_stride_state(const unsigned long long *src, int n, int stride, const unsigned long long *h, const unsigned long long *iv, const unsigned long long *t, unsigned long long *state_out)
{
    unsigned long long v[16];
    unsigned long long acc = 0ULL;
    int i;
    ptrdiff_t byte_stride;

    if (stride < 1) {
        stride = 1;
    }

    for (i = 0; i < 8; ++i) {
        v[i] = h[i] ^ (0x9e3779b97f4a7c15ULL + (unsigned long long)i * 0x100000001b3ULL);
    }
    for (; i < 16; ++i) {
        v[i] = iv[(i * 5 + 1) & 7] + (unsigned long long)(i * 17);
    }

    v[12] ^= t[0] + (unsigned long long)n;
    v[13] ^= t[1];

    byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(unsigned long long);

    const size_t vl4 = __riscv_vsetvl_e64m2(4);
    vuint64m2_t vacc = __riscv_vmv_v_x_u64m2(0, vl4);

    int vec_n = (n > 0) ? (n & ~3) : 0;
    for (i = 0; i < vec_n; i += 4) {
        const uint64_t *xbase = (const uint64_t *)(src + (long long)i * (long long)stride);
        vuint64m2_t vx = __riscv_vlse64_v_u64m2(xbase, byte_stride, vl4);

        vuint64m2_t vid = __riscv_vid_v_u64m2(vl4);
        vuint64m2_t idx = __riscv_vadd_vx_u64m2(vid, (uint64_t)i, vl4);

        vuint64m2_t lane = __riscv_vand_vx_u64m2(__riscv_vmul_vx_u64m2(idx, 3, vl4), 15, vl4);
        vuint64m2_t lane5 = __riscv_vand_vx_u64m2(__riscv_vadd_vx_u64m2(lane, 5, vl4), 15, vl4);
        vuint64m2_t lane11 = __riscv_vand_vx_u64m2(__riscv_vadd_vx_u64m2(lane, 11, vl4), 15, vl4);

        vuint64m2_t off_lane = __riscv_vsll_vx_u64m2(lane, 3, vl4);
        vuint64m2_t off5 = __riscv_vsll_vx_u64m2(lane5, 3, vl4);
        vuint64m2_t off11 = __riscv_vsll_vx_u64m2(lane11, 3, vl4);

        const uint64_t *vbase = (const uint64_t *)v;
        vuint64m2_t v_lane = __riscv_vluxei64_v_u64m2(vbase, off_lane, vl4);
        vuint64m2_t mix = __riscv_vxor_vv_u64m2(__riscv_vluxei64_v_u64m2(vbase, off5, vl4),
                                                __riscv_vluxei64_v_u64m2(vbase, off11, vl4), vl4);

        vbool32_t odd = __riscv_vmsne_vx_u64m2_b32(__riscv_vand_vx_u64m2(vx, 1, vl4), 0, vl4);

        vuint64m2_t vodd = __riscv_vadd_vv_u64m2(v_lane,
                                                 __riscv_vadd_vv_u64m2(__riscv_vxor_vv_u64m2(vx, mix, vl4),
                                                                      idx, vl4),
                                                 vl4);

        vuint64m2_t shamt = __riscv_vand_vx_u64m2(lane, 7, vl4);
        vuint64m2_t veven = __riscv_vxor_vv_u64m2(v_lane,
                                                  __riscv_vxor_vv_u64m2(__riscv_vadd_vv_u64m2(vx, mix, vl4),
                                                                       __riscv_vsll_vv_u64m2(idx, shamt, vl4), vl4),
                                                  vl4);

        vuint64m2_t vnew = __riscv_vmerge_vvm_u64m2(veven, vodd, odd, vl4);
        __riscv_vsuxei64_v_u64m2((uint64_t *)v, off_lane, vnew, vl4);

        vuint64m2_t shr_amt = __riscv_vadd_vx_u64m2(shamt, 1, vl4);
        vuint64m2_t term = __riscv_vxor_vv_u64m2(vnew, __riscv_vsrl_vv_u64m2(vx, shr_amt, vl4), vl4);
        vacc = __riscv_vadd_vv_u64m2(vacc, term, vl4);

        int lane_last = (int)(((uint64_t)(i + 3) * 3ULL) & 15ULL);
        v[(lane_last + 1) & 15] ^= (v[lane_last] >> 1);
    }

    if (vec_n < n) {
        size_t vl = __riscv_vsetvl_e64m2((size_t)(n - vec_n));
        const uint64_t *xbase = (const uint64_t *)(src + (long long)vec_n * (long long)stride);
        vuint64m2_t vx = __riscv_vlse64_v_u64m2(xbase, byte_stride, vl);

        vuint64m2_t vid = __riscv_vid_v_u64m2(vl);
        vuint64m2_t idx = __riscv_vadd_vx_u64m2(vid, (uint64_t)vec_n, vl);

        vuint64m2_t lane = __riscv_vand_vx_u64m2(__riscv_vmul_vx_u64m2(idx, 3, vl), 15, vl);
        vuint64m2_t lane5 = __riscv_vand_vx_u64m2(__riscv_vadd_vx_u64m2(lane, 5, vl), 15, vl);
        vuint64m2_t lane11 = __riscv_vand_vx_u64m2(__riscv_vadd_vx_u64m2(lane, 11, vl), 15, vl);

        vuint64m2_t off_lane = __riscv_vsll_vx_u64m2(lane, 3, vl);
        vuint64m2_t off5 = __riscv_vsll_vx_u64m2(lane5, 3, vl);
        vuint64m2_t off11 = __riscv_vsll_vx_u64m2(lane11, 3, vl);

        const uint64_t *vbase = (const uint64_t *)v;
        vuint64m2_t v_lane = __riscv_vluxei64_v_u64m2(vbase, off_lane, vl);
        vuint64m2_t mix = __riscv_vxor_vv_u64m2(__riscv_vluxei64_v_u64m2(vbase, off5, vl),
                                                __riscv_vluxei64_v_u64m2(vbase, off11, vl), vl);

        vbool32_t odd = __riscv_vmsne_vx_u64m2_b32(__riscv_vand_vx_u64m2(vx, 1, vl), 0, vl);

        vuint64m2_t vodd = __riscv_vadd_vv_u64m2(v_lane,
                                                 __riscv_vadd_vv_u64m2(__riscv_vxor_vv_u64m2(vx, mix, vl), idx,
                                                                      vl),
                                                 vl);

        vuint64m2_t shamt = __riscv_vand_vx_u64m2(lane, 7, vl);
        vuint64m2_t veven = __riscv_vxor_vv_u64m2(v_lane,
                                                  __riscv_vxor_vv_u64m2(__riscv_vadd_vv_u64m2(vx, mix, vl),
                                                                       __riscv_vsll_vv_u64m2(idx, shamt, vl), vl),
                                                  vl);

        vuint64m2_t vnew = __riscv_vmerge_vvm_u64m2(veven, vodd, odd, vl);
        __riscv_vsuxei64_v_u64m2((uint64_t *)v, off_lane, vnew, vl);

        vuint64m2_t shr_amt = __riscv_vadd_vx_u64m2(shamt, 1, vl);
        vuint64m2_t term = __riscv_vxor_vv_u64m2(vnew, __riscv_vsrl_vv_u64m2(vx, shr_amt, vl), vl);
        vacc = __riscv_vadd_vv_u64m2(vacc, term, vl);
    }

    uint64_t acc_buf[4];
    __riscv_vse64_v_u64m2(acc_buf, vacc, vl4);
    acc = (unsigned long long)(acc_buf[0] + acc_buf[1] + acc_buf[2] + acc_buf[3]);

    for (i = 0; i < 16; ++i) {
        state_out[i] = v[i];
        acc ^= v[i] + (acc << 1);
    }

    return acc;
}
