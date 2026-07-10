/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4665
 * Dataset record id: teacher::codenet_b4c2cd36f033cedf_variant_a::grounded_direct_v1
 * sample_id: codenet_b4c2cd36f033cedf_variant_a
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
int compact_prime_stride(const int *src, int n, int stride,
                         int *prime_buf, int prime_cap, int *prime_count,
                         int *dst, long long *sum_out) {
    int i, j;
    int write_idx = 0;
    int known = (prime_buf != 0 && prime_count != 0 && *prime_count > 0) ? *prime_count : 0;
    long long acc = 0;

    if (src == 0 || dst == 0 || n <= 0 || stride <= 0) {
        if (sum_out != 0) {
            *sum_out = 0;
        }
        if (prime_count != 0) {
            *prime_count = known;
        }
        return 0;
    }

    for (i = 0; i < n; ++i) {
        int v = src[i * stride];
        int x = (v < 0) ? -v : v;
        int composite = 0;

        if (x < 2) {
            if ((i & 1) == 0) {
                acc -= v;
            }
            continue;
        }

        for (j = 0; j < known; ++j) {
            int p = prime_buf[j];
            if (p > 1 && p <= x / p && x % p == 0) {
                composite = 1;
                break;
            }
        }

        if (!composite) {
            for (j = 2; j <= x / j; ++j) {
                if (x % j == 0) {
                    composite = 1;
                    break;
                }
            }
        }

        if (!composite) {
            int seen = 0;
            dst[write_idx++] = v;
            acc += v;

            for (j = 0; j < known; ++j) {
                if (prime_buf[j] == x) {
                    seen = 1;
                    break;
                }
            }

            if (!seen && prime_buf != 0 && known < prime_cap) {
                prime_buf[known++] = x;
            }
        } else if ((i % 3) == 0) {
            acc -= v;
        }
    }

    if (prime_count != 0) {
        *prime_count = known;
    }
    if (sum_out != 0) {
        *sum_out = acc;
    }
    return write_idx;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compact_prime_stride(const int *src, int n, int stride, int *prime_buf, int prime_cap, int *prime_count, int *dst, long long *sum_out)
{
    int i, j;
    int write_idx = 0;
    int known = (prime_buf != 0 && prime_count != 0 && *prime_count > 0) ? *prime_count : 0;
    long long acc = 0;

    if (src == 0 || dst == 0 || n <= 0 || stride <= 0) {
        if (sum_out != 0) {
            *sum_out = 0;
        }
        if (prime_count != 0) {
            *prime_count = known;
        }
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    for (i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vsrc = __riscv_vlse32_v_i32m1(src + (ptrdiff_t)i * (ptrdiff_t)stride, byte_stride, vl);

        vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(vsrc, 0, vl);
        vint32m1_t vneg = __riscv_vrsub_vx_i32m1(vsrc, 0, vl);
        vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vsrc, vneg, m_neg, vl);

        vbool32_t m_valid = __riscv_vmsgt_vx_i32m1_b32(vabs, 1, vl);
        vint32m1_t vlsb = __riscv_vand_vx_i32m1(vabs, 1, vl);
        vbool32_t m_even = __riscv_vmseq_vx_i32m1_b32(vlsb, 0, vl);
        vbool32_t m_is2 = __riscv_vmseq_vx_i32m1_b32(vabs, 2, vl);

        vbool32_t m_valid_even = __riscv_vmand_mm_b32(m_valid, m_even, vl);
        vbool32_t m_comp_even =
            __riscv_vmand_mm_b32(m_valid_even, __riscv_vmnot_m_b32(m_is2, vl), vl);
        vbool32_t m_odd = __riscv_vmand_mm_b32(m_valid, __riscv_vmnot_m_b32(m_even, vl), vl);

        vbool32_t m_comp_odd =
            __riscv_vmseq_vx_i32m1_b32(__riscv_vmv_v_x_i32m1(0, vl), 1, vl);

        for (int d = 3;; d += 2) {
            const vint32m1_t vdiv = __riscv_vdiv_vx_i32m1(vabs, d, vl);
            const vbool32_t m_ge = __riscv_vmsge_vx_i32m1_b32(vdiv, d, vl);
            const vbool32_t m_active =
                __riscv_vmand_mm_b32(m_odd, __riscv_vmnot_m_b32(m_comp_odd, vl), vl);
            const vbool32_t m_check = __riscv_vmand_mm_b32(m_active, m_ge, vl);
            if (__riscv_vcpop_m_b32(m_check, vl) == 0) {
                break;
            }

            const vint32m1_t vrem = __riscv_vrem_vx_i32m1(vabs, d, vl);
            const vbool32_t m_div0 = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);
            const vbool32_t m_hit = __riscv_vmand_mm_b32(m_div0, m_check, vl);
            m_comp_odd = __riscv_vmor_mm_b32(m_comp_odd, m_hit, vl);
        }

        const vbool32_t m_prime_odd =
            __riscv_vmand_mm_b32(m_odd, __riscv_vmnot_m_b32(m_comp_odd, vl), vl);
        const vbool32_t m_prime = __riscv_vmor_mm_b32(m_is2, m_prime_odd, vl);
        const vbool32_t m_composite = __riscv_vmor_mm_b32(m_comp_even, m_comp_odd, vl);

        const vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        const vuint32m1_t vgi = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
        const vbool32_t m_idx_even =
            __riscv_vmseq_vx_u32m1_b32(__riscv_vand_vx_u32m1(vgi, 1u, vl), 0u, vl);
        const vbool32_t m_small_even = __riscv_vmand_mm_b32(__riscv_vmnot_m_b32(m_valid, vl), m_idx_even, vl);

        const vbool32_t m_mod3_0 =
            __riscv_vmseq_vx_u32m1_b32(__riscv_vremu_vx_u32m1(vgi, 3u, vl), 0u, vl);
        const vbool32_t m_comp_mod3 = __riscv_vmand_mm_b32(m_composite, m_mod3_0, vl);

        vbool32_t m_sub = __riscv_vmor_mm_b32(m_small_even, m_comp_mod3, vl);

        vint32m1_t vcontrib = __riscv_vmv_v_x_i32m1(0, vl);
        vcontrib = __riscv_vmerge_vvm_i32m1(vcontrib, vsrc, m_prime, vl);
        vcontrib = __riscv_vmerge_vvm_i32m1(vcontrib, vneg, m_sub, vl);

        const vint64m2_t vcontrib64 = __riscv_vwcvt_x_x_v_i64m2(vcontrib, vl);
        vacc = __riscv_vadd_vv_i64m2(vacc, vcontrib64, vl);

        const size_t prime_cnt = __riscv_vcpop_m_b32(m_prime, vl);
        if (prime_cnt != 0) {
            const int out_base = write_idx;
            vint32m1_t packed = __riscv_vcompress_vm_i32m1(vsrc, m_prime, vl);
            __riscv_vse32_v_i32m1(dst + out_base, packed, prime_cnt);
            write_idx += (int)prime_cnt;

            for (int out = out_base; out < write_idx; ++out) {
                int v = dst[out];
                int x = (v < 0) ? -v : v;
                int seen = 0;

                if (prime_buf != 0) {
                    int jj = 0;
                    while (jj < known) {
                        size_t vlj = __riscv_vsetvl_e32m1((size_t)(known - jj));
                        vint32m1_t vp = __riscv_vle32_v_i32m1((const int32_t *)(prime_buf + jj), vlj);
                        vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vp, (int32_t)x, vlj);
                        if (__riscv_vcpop_m_b32(meq, vlj) != 0) {
                            seen = 1;
                            break;
                        }
                        jj += (int)vlj;
                    }
                }

                if (!seen && prime_buf != 0 && known < prime_cap) {
                    prime_buf[known++] = x;
                }
            }
        }

        i += (int)vl;
    }

    acc = (long long)__riscv_vmv_x_s_i64m1_i64(
        __riscv_vredsum_vs_i64m2_i64m1(vacc, __riscv_vmv_v_x_i64m1(0, 1), vlmax));

    if (prime_count != 0) {
        *prime_count = known;
    }
    if (sum_out != 0) {
        *sum_out = acc;
    }
    return write_idx;
}
