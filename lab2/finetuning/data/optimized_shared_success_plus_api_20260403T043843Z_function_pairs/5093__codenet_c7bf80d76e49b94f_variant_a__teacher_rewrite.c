/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5093
 * Dataset record id: teacher::codenet_c7bf80d76e49b94f_variant_a::grounded_direct_v1
 * sample_id: codenet_c7bf80d76e49b94f_variant_a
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
int sieve_stride_reduce(int n, int *mark, int *prime_out, const int *data, int stride, long long *score_out)
{
    if (n < 2 || stride <= 0) {
        if (score_out) {
            *score_out = 0;
        }
        return 0;
    }

    mark[0] = 0;
    mark[1] = 0;
    for (int i = 2; i <= n; ++i) {
        mark[i] = 1;
    }

    int count = 0;
    long long score = 0;

    for (int i = 2; i <= n; ++i) {
        if (mark[i]) {
            prime_out[count++] = i;
            score += (long long)data[(i - 1) * stride];

            for (int j = i + i; j <= n; j += i) {
                int idx = (j - 1) * stride;
                if (mark[j]) {
                    mark[j] = 0;
                    score -= (long long)data[idx];
                } else if (((j / i) & 1) != 0) {
                    score += (long long)data[idx] / 2;
                }
            }
        } else if ((i & 1) == 0) {
            score += (long long)data[(i - 1) * stride];
        }
    }

    if (score_out) {
        *score_out = score;
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sieve_stride_reduce(int n, int *mark, int *prime_out, const int *data, int stride, long long *score_out)
{
    if (n < 2 || stride <= 0) {
        if (score_out) {
            *score_out = 0;
        }
        return 0;
    }

    mark[0] = 0;
    mark[1] = 0;
    for (int i = 2; i <= n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i + 1));
        __riscv_vse32_v_i32m1(mark + i, __riscv_vmv_v_x_i32m1(1, vl), vl);
        i += (int)vl;
    }

    int64_t data_cache[n + 1];
    {
        ptrdiff_t data_bstride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
        for (int i = 1; i <= n;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i + 1));
            vint32m1_t v32 = __riscv_vlse32_v_i32m1((const int32_t *)(data + (i - 1) * stride), data_bstride, vl);
            vint64m2_t v64 = __riscv_vwadd_vx_i64m2(v32, 0, vl);
            __riscv_vse64_v_i64m2((int64_t *)(data_cache + i), v64, vl);
            i += (int)vl;
        }
    }

    int count = 0;
    long long score_scalar = 0;

    size_t vlmax = __riscv_vsetvl_e64m2((size_t)-1);
    vint64m2_t vacc = __riscv_vundefined_i64m2();
    vbool32_t m_laneodd;
    if (vlmax > 0) {
        vacc = __riscv_vmv_v_x_i64m2(0, vlmax);
        vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
        vuint32m1_t vid_odd = __riscv_vand_vx_u32m1(vid, 1, vlmax);
        m_laneodd = __riscv_vmsne_vx_u32m1_b32(vid_odd, 0, vlmax);
    }

    for (int i = 2; i <= n; ++i) {
        if (mark[i]) {
            prime_out[count++] = i;
            score_scalar += (long long)data_cache[i];

            ptrdiff_t mark_bstride = (ptrdiff_t)i * (ptrdiff_t)sizeof(int);
            ptrdiff_t cache_bstride = (ptrdiff_t)i * (ptrdiff_t)sizeof(int64_t);

            int j = i + i;
            while (vlmax > 0 && j <= n) {
                int remaining = (n - j) / i + 1;
                if (remaining < (int)vlmax) {
                    break;
                }
                size_t vl = vlmax;

                vint32m1_t vmark = __riscv_vlse32_v_i32m1((const int32_t *)(mark + j), mark_bstride, vl);
                vbool32_t m_mark = __riscv_vmsne_vx_i32m1_b32(vmark, 0, vl);

                vint64m2_t vval = __riscv_vlse64_v_i64m2((const int64_t *)(data_cache + j), cache_bstride, vl);

                vint64m2_t vhalf = __riscv_vsra_vx_i64m2(vval, 1, vl);
                vint64m2_t vsign = __riscv_vsra_vx_i64m2(vval, 63, vl);
                vint64m2_t vodd = __riscv_vand_vx_i64m2(vval, 1, vl);
                vint64m2_t vcorr = __riscv_vand_vv_i64m2(vodd, vsign, vl);
                vhalf = __riscv_vadd_vv_i64m2(vhalf, vcorr, vl);

                int q0 = j / i;
                vbool32_t m_qodd = ((q0 & 1) == 0) ? m_laneodd : __riscv_vmnot_m_b32(m_laneodd, vl);

                vint64m2_t vzero = __riscv_vmv_v_x_i64m2(0, vl);
                vint64m2_t vdelta_nm = __riscv_vmerge_vvm_i64m2(vzero, vhalf, m_qodd, vl);
                vint64m2_t vneg = __riscv_vneg_v_i64m2(vval, vl);
                vint64m2_t vdelta = __riscv_vmerge_vvm_i64m2(vdelta_nm, vneg, m_mark, vl);

                vacc = __riscv_vadd_vv_i64m2(vacc, vdelta, vl);
                __riscv_vsse32_v_i32m1(mark + j, mark_bstride, __riscv_vmv_v_x_i32m1(0, vl), vl);

                j += (int)vl * i;
            }

            for (; j <= n; j += i) {
                if (mark[j]) {
                    mark[j] = 0;
                    score_scalar -= (long long)data_cache[j];
                } else if (((j / i) & 1) != 0) {
                    score_scalar += (long long)(data_cache[j] / 2);
                }
            }
        } else if ((i & 1) == 0) {
            score_scalar += (long long)data_cache[i];
        }
    }

    long long score = score_scalar;
    if (vlmax > 0) {
        vint64m1_t v0 = __riscv_vmv_v_x_i64m1(0, 1);
        vint64m1_t v_sum = __riscv_vredsum_vs_i64m2_i64m1(vacc, v0, vlmax);
        score += (long long)__riscv_vmv_x_s_i64m1_i64(v_sum);
    }

    if (score_out) {
        *score_out = score;
    }
    return count;
}
