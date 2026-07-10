/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5275
 * Dataset record id: teacher::codenet_d1a439d773f5b127_variant_a::grounded_direct_v1
 * sample_id: codenet_d1a439d773f5b127_variant_a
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
int stride_prime_reduce(const int *data, int n, int maxn, int step, int *spf, int *primes, int *hist) {
    int i, j, prime_count, total;
    if (!data || !spf || !primes || !hist || n <= 0 || maxn <= 2) {
        return 0;
    }

    for (i = 0; i < maxn; ++i) {
        spf[i] = 0;
        hist[i] = 0;
    }
    spf[1] = 1;

    prime_count = 0;
    for (i = 2; i < maxn; ++i) {
        if (spf[i] == 0) {
            spf[i] = i;
            primes[prime_count++] = i;
        }
        for (j = 0; j < prime_count; ++j) {
            int p = primes[j];
            long long composite = (long long)i * (long long)p;
            if (composite >= maxn || p > spf[i]) {
                break;
            }
            spf[(int)composite] = p;
        }
    }

    if (step <= 0) {
        step = 1;
    }

    total = 0;
    for (i = 0; i < n; i += step) {
        int v = data[i];
        int idx = v < 0 ? -v : v;
        idx %= maxn;

        if (idx < 2) {
            hist[idx] += v;
        } else if ((v & 1) == 0) {
            hist[idx] += spf[idx];
        } else {
            hist[idx] -= spf[idx];
        }

        if ((idx % step) == 0) {
            total += hist[idx];
        } else if (hist[idx] > 0) {
            total += hist[idx] / (1 + (spf[idx] & 1));
        } else {
            total += (-hist[idx]) % (spf[idx] + 1);
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_prime_reduce(const int *data, int n, int maxn, int step, int *spf, int *primes, int *hist)
{
    int i, j, prime_count, total;
    if (!data || !spf || !primes || !hist || n <= 0 || maxn <= 2) {
        return 0;
    }

    i = 0;
    while (i < maxn) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(maxn - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(spf + i, vz, vl);
        __riscv_vse32_v_i32m1(hist + i, vz, vl);
        i += (int)vl;
    }
    spf[1] = 1;

    prime_count = 0;
    for (i = 2; i < maxn; ++i) {
        if (spf[i] == 0) {
            spf[i] = i;
            primes[prime_count++] = i;
        }
        for (j = 0; j < prime_count; ++j) {
            int p = primes[j];
            long long composite = (long long)i * (long long)p;
            if (composite >= maxn || p > spf[i]) {
                break;
            }
            spf[(int)composite] = p;
        }
    }

    if (step <= 0) {
        step = 1;
    }

    total = 0;
    {
        int scalar_total = 0;
        int count = ((n - 1) / step) + 1;
        ptrdiff_t byte_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int);

        size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
        vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

        int t = 0;
        while (t < count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - t));

            const int *base = data + (ptrdiff_t)t * (ptrdiff_t)step;
            vint32m1_t v = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
            vuint32m1_t vu = __riscv_vlse32_v_u32m1((const unsigned int *)base, byte_stride, vl);

            vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(v, 0, vl);
            vuint32m1_t vzero_u = __riscv_vmv_v_x_u32m1(0, vl);
            vuint32m1_t vneg_u = __riscv_vsub_vv_u32m1(vzero_u, vu, vl);
            vuint32m1_t vabs_u = __riscv_vmerge_vvm_u32m1(vu, vneg_u, mneg, vl);

            vint32m1_t vabs_i = __riscv_vreinterpret_v_u32m1_i32m1(vabs_u);
            vint32m1_t vidx = __riscv_vrem_vx_i32m1(vabs_i, maxn, vl);

            int has_dup = 0;
            if (vl > 1) {
                vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                for (size_t s = 1; s < vl; ++s) {
                    vint32m1_t vshift = __riscv_vslidedown_vx_i32m1(vidx, (long)s, vl);
                    vbool32_t meq = __riscv_vmseq_vv_i32m1_b32(vidx, vshift, vl);
                    vbool32_t mvalid = __riscv_vmsltu_vx_u32m1_b32(vid, (unsigned)(vl - s), vl);
                    vbool32_t mdup = __riscv_vmand_mm_b32(meq, mvalid, vl);
                    if (__riscv_vfirst_m_b32(mdup, vl) >= 0) {
                        has_dup = 1;
                        break;
                    }
                }
            }

            if (has_dup) {
                for (size_t lane = 0; lane < vl; ++lane) {
                    int pos = (t + (int)lane) * step;
                    int vv = data[pos];
                    int idx = vv < 0 ? -vv : vv;
                    idx %= maxn;

                    if (idx < 2) {
                        hist[idx] += vv;
                    } else if ((vv & 1) == 0) {
                        hist[idx] += spf[idx];
                    } else {
                        hist[idx] -= spf[idx];
                    }

                    if ((idx % step) == 0) {
                        scalar_total += hist[idx];
                    } else if (hist[idx] > 0) {
                        scalar_total += hist[idx] / (1 + (spf[idx] & 1));
                    } else {
                        scalar_total += (-hist[idx]) % (spf[idx] + 1);
                    }
                }
                t += (int)vl;
                continue;
            }

            vuint32m1_t idx_u = __riscv_vreinterpret_v_i32m1_u32m1(vidx);
            vuint32m1_t idx_bytes = __riscv_vsll_vx_u32m1(idx_u, 2, vl);

            vint32m1_t vspf = __riscv_vluxei32_v_i32m1(spf, idx_bytes, vl);
            vint32m1_t vhist = __riscv_vluxei32_v_i32m1(hist, idx_bytes, vl);

            vbool32_t midx_lt2 = __riscv_vmslt_vx_i32m1_b32(vidx, 2, vl);
            vbool32_t meven = __riscv_vmseq_vx_i32m1_b32(__riscv_vand_vx_i32m1(v, 1, vl), 0, vl);

            vint32m1_t vneg_spf = __riscv_vrsub_vx_i32m1(vspf, 0, vl);
            vint32m1_t vdelta_n2 = __riscv_vmerge_vvm_i32m1(vneg_spf, vspf, meven, vl);
            vint32m1_t vdelta = __riscv_vmerge_vvm_i32m1(vdelta_n2, v, midx_lt2, vl);

            vint32m1_t vhist_new = __riscv_vadd_vv_i32m1(vhist, vdelta, vl);
            __riscv_vsuxei32_v_i32m1(hist, idx_bytes, vhist_new, vl);

            vint32m1_t vmod = __riscv_vrem_vx_i32m1(vidx, step, vl);
            vbool32_t mmod0 = __riscv_vmseq_vx_i32m1_b32(vmod, 0, vl);
            vbool32_t mhist_pos = __riscv_vmsgt_vx_i32m1_b32(vhist_new, 0, vl);

            vint32m1_t vspf_and1 = __riscv_vand_vx_i32m1(vspf, 1, vl);
            vbool32_t mdiv2 = __riscv_vmsne_vx_i32m1_b32(vspf_and1, 0, vl);
            vint32m1_t vhalf = __riscv_vsra_vx_i32m1(vhist_new, 1, vl);
            vint32m1_t vpos = __riscv_vmerge_vvm_i32m1(vhist_new, vhalf, mdiv2, vl);

            vint32m1_t vneg_hist = __riscv_vrsub_vx_i32m1(vhist_new, 0, vl);
            vint32m1_t vspf_p1 = __riscv_vadd_vx_i32m1(vspf, 1, vl);
            vint32m1_t vrem = __riscv_vrem_vv_i32m1(vneg_hist, vspf_p1, vl);

            vint32m1_t vnon0 = __riscv_vmerge_vvm_i32m1(vrem, vpos, mhist_pos, vl);
            vint32m1_t vcontrib = __riscv_vmerge_vvm_i32m1(vnon0, vhist_new, mmod0, vl);

            vsum = __riscv_vadd_vv_i32m1(vsum, vcontrib, vl);

            t += (int)vl;
        }

        __riscv_vsetvl_e32m1(vlmax);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
        total = scalar_total + __riscv_vmv_x_s_i32m1_i32(vred);
    }

    return total;
}
