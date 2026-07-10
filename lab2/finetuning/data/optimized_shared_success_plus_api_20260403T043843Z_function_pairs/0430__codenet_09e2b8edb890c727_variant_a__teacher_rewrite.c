/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0430
 * Dataset record id: teacher::codenet_09e2b8edb890c727_variant_a::grounded_direct_v1
 * sample_id: codenet_09e2b8edb890c727_variant_a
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
int rank3_strided_reduce(const int *data, int n, int stride, int top3[3]) {
    long long acc = 0;
    int best[3] = { -2147483647 - 1, -2147483647 - 1, -2147483647 - 1 };

    if (top3) {
        top3[0] = 0;
        top3[1] = 0;
        top3[2] = 0;
    }
    if (!data || !top3 || n <= 0 || stride <= 0) {
        return 0;
    }

    for (int idx = 0, step = 0; idx < n; idx += stride, ++step) {
        int v = data[idx];

        if (v > best[0]) {
            best[2] = best[1];
            best[1] = best[0];
            best[0] = v;
        } else if (v > best[1]) {
            best[2] = best[1];
            best[1] = v;
        } else if (v > best[2]) {
            best[2] = v;
        }

        if ((v & 1) == 0) {
            acc += (long long)v * (step + 1);
        } else {
            acc -= (long long)v * (step + 1);
        }
    }

    int k = 0;
    while (k < 3) {
        if (best[k] != (-2147483647 - 1)) {
            top3[k] = best[k];
        }
        acc += (long long)top3[k] * (k + 1);
        ++k;
    }

    if (acc > 2147483647LL) return 2147483647;
    if (acc < (-2147483647LL - 1LL)) return -2147483647 - 1;
    return (int)acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int rank3_strided_reduce(const int *data, int n, int stride, int top3[3])
{
    int best0 = INT32_MIN;
    int best1 = INT32_MIN;
    int best2 = INT32_MIN;

    if (top3) {
        top3[0] = 0;
        top3[1] = 0;
        top3[2] = 0;
    }
    if (!data || !top3 || n <= 0 || stride <= 0) {
        return 0;
    }

    int count = (int)(((long long)n + (long long)stride - 1LL) / (long long)stride);
    if (count <= 0) {
        return 0;
    }

    size_t vlmax64 = __riscv_vsetvl_e64m2((size_t)-1);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax64);

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    for (int i = 0; i < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
        const int *base = data + (ptrdiff_t)i * (ptrdiff_t)stride;
        vint32m1_t v = __riscv_vlse32_v_i32m1(base, byte_stride, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t w_u32 = __riscv_vadd_vx_u32m1(vid, (uint32_t)(i + 1), vl);
        vint32m1_t w = __riscv_vreinterpret_v_u32m1_i32m1(w_u32);

        vint64m2_t term = __riscv_vwmul_vv_i64m2(v, w, vl);
        vint32m1_t vlsb = __riscv_vand_vx_i32m1(v, 1, vl);
        vbool32_t m_odd = __riscv_vmsne_vx_i32m1_b32(vlsb, 0, vl);
        vint64m2_t term_neg = __riscv_vneg_v_i64m2(term, vl);
        term = __riscv_vmerge_vvm_i64m2(term, term_neg, m_odd, vl);
        vacc = __riscv_vadd_vv_i64m2(vacc, term, vl);

        vint32m1_t vmax_init = __riscv_vmv_v_x_i32m1(INT32_MIN, vl);
        vint32m1_t vmax_vec = __riscv_vredmax_vs_i32m1_i32m1(v, vmax_init, vl);
        int32_t max1 = __riscv_vmv_x_s_i32m1_i32(vmax_vec);
        vbool32_t meq1 = __riscv_vmseq_vx_i32m1_b32(v, max1, vl);
        size_t cnt1 = __riscv_vcpop_m_b32(meq1, vl);

        int32_t t0 = max1;
        int32_t t1 = INT32_MIN;
        int32_t t2 = INT32_MIN;

        if (cnt1 >= 2) {
            t1 = max1;
        }
        if (cnt1 >= 3) {
            t2 = max1;
        } else {
            vint32m1_t v_no1 = __riscv_vmerge_vxm_i32m1(v, INT32_MIN, meq1, vl);
            vint32m1_t vmax2_vec = __riscv_vredmax_vs_i32m1_i32m1(v_no1, vmax_init, vl);
            int32_t max2 = __riscv_vmv_x_s_i32m1_i32(vmax2_vec);

            if (cnt1 == 2) {
                t2 = max2;
            } else if (cnt1 == 1) {
                t1 = max2;

                vbool32_t meq2 = __riscv_vmseq_vx_i32m1_b32(v, max2, vl);
                size_t cnt2 = __riscv_vcpop_m_b32(meq2, vl);
                if (cnt2 >= 2) {
                    t2 = max2;
                } else {
                    vint32m1_t v_no12 = __riscv_vmerge_vxm_i32m1(v, INT32_MIN, meq1, vl);
                    v_no12 = __riscv_vmerge_vxm_i32m1(v_no12, INT32_MIN, meq2, vl);
                    vint32m1_t vmax3_vec = __riscv_vredmax_vs_i32m1_i32m1(v_no12, vmax_init, vl);
                    t2 = __riscv_vmv_x_s_i32m1_i32(vmax3_vec);
                }
            }
        }

        int32_t vals[3] = { t0, t1, t2 };
        for (int u = 0; u < 3; ++u) {
            int32_t vv = vals[u];
            if (vv > best0) {
                best2 = best1;
                best1 = best0;
                best0 = vv;
            } else if (vv > best1) {
                best2 = best1;
                best1 = vv;
            } else if (vv > best2) {
                best2 = vv;
            }
        }

        i += (int)vl;
    }

    size_t vlred = __riscv_vsetvl_e64m2((size_t)-1);
    vint64m1_t vzero1 = __riscv_vmv_v_x_i64m1(0, vlred);
    vint64m1_t vsum1 = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero1, vlred);
    long long acc = (long long)__riscv_vmv_x_s_i64m1_i64(vsum1);

    int best[3] = { best0, best1, best2 };
    for (int k = 0; k < 3; ++k) {
        if (best[k] != INT32_MIN) {
            top3[k] = best[k];
        }
        acc += (long long)top3[k] * (long long)(k + 1);
    }

    if (acc > 2147483647LL) return 2147483647;
    if (acc < (-2147483647LL - 1LL)) return -2147483647 - 1;
    return (int)acc;
}
