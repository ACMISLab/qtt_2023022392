/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2718
 * Dataset record id: teacher::codenet_647040967bcc8b2b_variant_a::grounded_direct_v1
 * sample_id: codenet_647040967bcc8b2b_variant_a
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
int accumulate_strided_keyed_bins(const unsigned char *data, int n,
                                  const unsigned char *key, int kk,
                                  unsigned long long *bins, int bin_count,
                                  int stride)
{
    int i;
    unsigned long long total = 0ULL;

    if (!data || !bins || bin_count <= 0 || stride <= 0 || n <= 0) {
        return 0;
    }

    for (i = 0; i < bin_count; ++i) {
        bins[i] = 0ULL;
    }

    if (key && kk > 0) {
        for (i = 0; i < kk; ++i) {
            int b = (i * 3 + (i >> 1)) % bin_count;
            int shift = (i & 7) * 8;
            bins[b] ^= ((unsigned long long)key[i]) << shift;
        }
    }

    for (i = 0; i < n; i += stride) {
        int step = i / stride;
        int b = (step + (int)(data[i] & 3U)) % bin_count;
        unsigned long long v = (unsigned long long)data[i];
        unsigned long long mix = v ^ (v << ((unsigned)step & 7U)) ^ bins[b];

        if ((mix & 1ULL) != 0ULL) {
            bins[b] += mix + (unsigned long long)step;
        } else {
            bins[b] ^= mix + (unsigned long long)(b + 1);
        }

        total += bins[b] ^ (unsigned long long)b;
    }

    bins[0] ^= total;
    return (key && kk > 0) ? 1 : 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_strided_keyed_bins(const unsigned char *data, int n, const unsigned char *key, int kk, unsigned long long *bins, int bin_count, int stride)
{
    unsigned long long total_scalar = 0ULL;

    if (!data || !bins || bin_count <= 0 || stride <= 0 || n <= 0) {
        return 0;
    }

    for (int i = 0; i < bin_count; ++i) {
        bins[i] = 0ULL;
    }

    if (key && kk > 0) {
        for (int i = 0; i < kk; ++i) {
            int b = (i * 3 + (i >> 1)) % bin_count;
            int shift = (i & 7) * 8;
            bins[b] ^= ((unsigned long long)key[i]) << shift;
        }
    }

    const int total_steps = (n - 1) / stride + 1;

    if (total_steps >= 2) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)total_steps);
        if (vl >= 2) {
            const size_t vl_step = vl;
            vuint64m1_t vtot = __riscv_vmv_v_x_u64m1(0, vl_step);
            vuint64m1_t vid = __riscv_vid_v_u64m1(vl_step);
            const vuint64m1_t vone64 = __riscv_vmv_v_x_u64m1(1, vl_step);
            const vuint64m1_t vthree = __riscv_vmv_v_x_u64m1(3, vl_step);
            const vuint64m1_t vseven = __riscv_vmv_v_x_u64m1(7, vl_step);

            int step_base = 0;
            const int last_full = total_steps - (int)vl_step;

            while (step_base <= last_full) {
                const unsigned char *basep = data + (size_t)step_base * (size_t)stride;

                vuint8mf8_t vdata8 = __riscv_vlse8_v_u8mf8(basep, (ptrdiff_t)stride, vl_step);
                vuint64m1_t v = __riscv_vzext_vf8_u64m1(vdata8, vl_step);

                vuint64m1_t vstep = __riscv_vadd_vx_u64m1(vid, (uint64_t)step_base, vl_step);
                vuint64m1_t b = __riscv_vadd_vv_u64m1(vstep, __riscv_vand_vv_u64m1(v, vthree, vl_step), vl_step);
                b = __riscv_vremu_vx_u64m1(b, (uint64_t)bin_count, vl_step);

                int dup = 0;
                for (size_t s = 1; s < vl_step; ++s) {
                    vuint64m1_t b_shift = __riscv_vslidedown_vx_u64m1(b, (long)s, vl_step);
                    const size_t vl2 = vl_step - s;
                    vbool64_t eq = __riscv_vmseq_vv_u64m1_b64(b, b_shift, vl2);
                    if (__riscv_vcpop_m_b64(eq, vl2) != 0) {
                        dup = 1;
                        break;
                    }
                }

                if (dup) {
                    for (size_t t = 0; t < vl_step; ++t) {
                        int step = step_base + (int)t;
                        int idx = step * stride;
                        unsigned long long vv = (unsigned long long)data[idx];
                        int bb = (step + (int)(vv & 3ULL)) % bin_count;
                        unsigned long long mix = vv ^ (vv << ((unsigned)step & 7U)) ^ bins[bb];

                        if ((mix & 1ULL) != 0ULL) {
                            bins[bb] += mix + (unsigned long long)step;
                        } else {
                            bins[bb] ^= mix + (unsigned long long)(bb + 1);
                        }

                        total_scalar += bins[bb] ^ (unsigned long long)bb;
                    }
                } else {
                    vuint64m1_t off = __riscv_vsll_vx_u64m1(b, 3, vl_step);
                    vuint64m1_t old = __riscv_vluxei64_v_u64m1((const uint64_t *)bins, off, vl_step);

                    vuint64m1_t sh = __riscv_vand_vv_u64m1(vstep, vseven, vl_step);
                    vuint64m1_t vsh = __riscv_vsll_vv_u64m1(v, sh, vl_step);
                    vuint64m1_t mix = __riscv_vxor_vv_u64m1(__riscv_vxor_vv_u64m1(v, vsh, vl_step), old, vl_step);

                    vuint64m1_t mix1 = __riscv_vand_vv_u64m1(mix, vone64, vl_step);
                    vbool64_t modd = __riscv_vmsne_vx_u64m1_b64(mix1, 0, vl_step);

                    vuint64m1_t addv = __riscv_vadd_vv_u64m1(mix, vstep, vl_step);
                    vuint64m1_t bx1 = __riscv_vadd_vv_u64m1(b, vone64, vl_step);
                    vuint64m1_t xorv = __riscv_vadd_vv_u64m1(mix, bx1, vl_step);

                    vuint64m1_t res_add = __riscv_vadd_vv_u64m1(old, addv, vl_step);
                    vuint64m1_t res_xor = __riscv_vxor_vv_u64m1(old, xorv, vl_step);
                    vuint64m1_t newb = __riscv_vmerge_vvm_u64m1(res_xor, res_add, modd, vl_step);

                    __riscv_vsuxei64_v_u64m1((uint64_t *)bins, off, newb, vl_step);

                    vuint64m1_t contrib = __riscv_vxor_vv_u64m1(newb, b, vl_step);
                    vtot = __riscv_vadd_vv_u64m1(vtot, contrib, vl_step);
                }

                step_base += (int)vl_step;
            }

            for (int step = step_base; step < total_steps; ++step) {
                int idx = step * stride;
                unsigned long long vv = (unsigned long long)data[idx];
                int b = (step + (int)(vv & 3ULL)) % bin_count;
                unsigned long long mix = vv ^ (vv << ((unsigned)step & 7U)) ^ bins[b];

                if ((mix & 1ULL) != 0ULL) {
                    bins[b] += mix + (unsigned long long)step;
                } else {
                    bins[b] ^= mix + (unsigned long long)(b + 1);
                }

                total_scalar += bins[b] ^ (unsigned long long)b;
            }

            vuint64m1_t vred = __riscv_vredsum_vs_u64m1_u64m1(vtot, __riscv_vmv_v_x_u64m1(0, vl_step), vl_step);
            total_scalar += (unsigned long long)__riscv_vmv_x_s_u64m1_u64(vred);
        } else {
            for (int step = 0; step < total_steps; ++step) {
                int idx = step * stride;
                unsigned long long vv = (unsigned long long)data[idx];
                int b = (step + (int)(vv & 3ULL)) % bin_count;
                unsigned long long mix = vv ^ (vv << ((unsigned)step & 7U)) ^ bins[b];

                if ((mix & 1ULL) != 0ULL) {
                    bins[b] += mix + (unsigned long long)step;
                } else {
                    bins[b] ^= mix + (unsigned long long)(b + 1);
                }

                total_scalar += bins[b] ^ (unsigned long long)b;
            }
        }
    } else {
        for (int step = 0; step < total_steps; ++step) {
            int idx = step * stride;
            unsigned long long vv = (unsigned long long)data[idx];
            int b = (step + (int)(vv & 3ULL)) % bin_count;
            unsigned long long mix = vv ^ (vv << ((unsigned)step & 7U)) ^ bins[b];

            if ((mix & 1ULL) != 0ULL) {
                bins[b] += mix + (unsigned long long)step;
            } else {
                bins[b] ^= mix + (unsigned long long)(b + 1);
            }

            total_scalar += bins[b] ^ (unsigned long long)b;
        }
    }

    bins[0] ^= total_scalar;
    return (key && kk > 0) ? 1 : 0;
}
