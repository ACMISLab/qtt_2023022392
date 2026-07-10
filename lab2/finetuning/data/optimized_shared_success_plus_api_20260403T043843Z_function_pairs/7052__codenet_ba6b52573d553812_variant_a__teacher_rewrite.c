/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7052
 * Dataset record id: teacher::codenet_ba6b52573d553812_variant_a::grounded_direct_v1
 * sample_id: codenet_ba6b52573d553812_variant_a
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
int compute_stride_match_score(const int *a, const int *b, int n, int stride, int *exact_out, int *partial_out) {
    int freq_a[10];
    int freq_b[10];
    int exact = 0;
    int partial = 0;
    int score = 0;

    for (int d = 0; d < 10; ++d) {
        freq_a[d] = 0;
        freq_b[d] = 0;
    }

    for (int i = 0; i < n; ++i) {
        int ai = a[i * stride];
        int bi = b[i * stride];

        if (ai == bi) {
            exact += 1;
            score += 3;
        } else {
            score -= 1;
        }

        if (ai >= 0 && ai < 10) {
            freq_a[ai] += 1;
            if (freq_a[ai] > 2) {
                score -= 1;
            }
        }

        if (bi >= 0 && bi < 10) {
            freq_b[bi] += 1;
            if (freq_b[bi] > 2) {
                score -= 1;
            }
        }
    }

    for (int d = 0; d < 10; ++d) {
        partial += (freq_a[d] < freq_b[d]) ? freq_a[d] : freq_b[d];
    }

    partial -= exact;
    if (partial < 0) {
        partial = 0;
    }

    score += partial;

    if (exact_out != 0) {
        *exact_out = exact;
    }
    if (partial_out != 0) {
        *partial_out = partial;
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_stride_match_score(const int *a, const int *b, int n, int stride, int *exact_out, int *partial_out)
{
    int freq_a[10];
    int freq_b[10];

    if (n <= 0) {
        if (exact_out) {
            *exact_out = 0;
        }
        if (partial_out) {
            *partial_out = 0;
        }
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vuint32m1_t zero_max = __riscv_vmv_v_x_u32m1(0, vlmax);
    vuint32m1_t exact_acc = zero_max;
    vuint32m1_t fa0 = zero_max, fa1 = zero_max, fa2 = zero_max, fa3 = zero_max, fa4 = zero_max;
    vuint32m1_t fa5 = zero_max, fa6 = zero_max, fa7 = zero_max, fa8 = zero_max, fa9 = zero_max;
    vuint32m1_t fb0 = zero_max, fb1 = zero_max, fb2 = zero_max, fb3 = zero_max, fb4 = zero_max;
    vuint32m1_t fb5 = zero_max, fb6 = zero_max, fb7 = zero_max, fb8 = zero_max, fb9 = zero_max;

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        const int32_t *pa = (const int32_t *)(a + (ptrdiff_t)i * (ptrdiff_t)stride);
        const int32_t *pb = (const int32_t *)(b + (ptrdiff_t)i * (ptrdiff_t)stride);

        vint32m1_t va = __riscv_vlse32_v_i32m1(pa, byte_stride, vl);
        vint32m1_t vb = __riscv_vlse32_v_i32m1(pb, byte_stride, vl);

        vuint32m1_t z = __riscv_vmv_v_x_u32m1(0, vl);

        vbool32_t meq = __riscv_vmseq_vv_i32m1_b32(va, vb, vl);
        vuint32m1_t veq = __riscv_vmerge_vxm_u32m1(z, 1, meq, vl);
        exact_acc = __riscv_vadd_vv_u32m1(exact_acc, veq, vl);

        vbool32_t ma0 = __riscv_vmseq_vx_i32m1_b32(va, 0, vl);
        vbool32_t mb0 = __riscv_vmseq_vx_i32m1_b32(vb, 0, vl);
        fa0 = __riscv_vadd_vv_u32m1(fa0, __riscv_vmerge_vxm_u32m1(z, 1, ma0, vl), vl);
        fb0 = __riscv_vadd_vv_u32m1(fb0, __riscv_vmerge_vxm_u32m1(z, 1, mb0, vl), vl);

        vbool32_t ma1 = __riscv_vmseq_vx_i32m1_b32(va, 1, vl);
        vbool32_t mb1 = __riscv_vmseq_vx_i32m1_b32(vb, 1, vl);
        fa1 = __riscv_vadd_vv_u32m1(fa1, __riscv_vmerge_vxm_u32m1(z, 1, ma1, vl), vl);
        fb1 = __riscv_vadd_vv_u32m1(fb1, __riscv_vmerge_vxm_u32m1(z, 1, mb1, vl), vl);

        vbool32_t ma2 = __riscv_vmseq_vx_i32m1_b32(va, 2, vl);
        vbool32_t mb2 = __riscv_vmseq_vx_i32m1_b32(vb, 2, vl);
        fa2 = __riscv_vadd_vv_u32m1(fa2, __riscv_vmerge_vxm_u32m1(z, 1, ma2, vl), vl);
        fb2 = __riscv_vadd_vv_u32m1(fb2, __riscv_vmerge_vxm_u32m1(z, 1, mb2, vl), vl);

        vbool32_t ma3 = __riscv_vmseq_vx_i32m1_b32(va, 3, vl);
        vbool32_t mb3 = __riscv_vmseq_vx_i32m1_b32(vb, 3, vl);
        fa3 = __riscv_vadd_vv_u32m1(fa3, __riscv_vmerge_vxm_u32m1(z, 1, ma3, vl), vl);
        fb3 = __riscv_vadd_vv_u32m1(fb3, __riscv_vmerge_vxm_u32m1(z, 1, mb3, vl), vl);

        vbool32_t ma4 = __riscv_vmseq_vx_i32m1_b32(va, 4, vl);
        vbool32_t mb4 = __riscv_vmseq_vx_i32m1_b32(vb, 4, vl);
        fa4 = __riscv_vadd_vv_u32m1(fa4, __riscv_vmerge_vxm_u32m1(z, 1, ma4, vl), vl);
        fb4 = __riscv_vadd_vv_u32m1(fb4, __riscv_vmerge_vxm_u32m1(z, 1, mb4, vl), vl);

        vbool32_t ma5 = __riscv_vmseq_vx_i32m1_b32(va, 5, vl);
        vbool32_t mb5 = __riscv_vmseq_vx_i32m1_b32(vb, 5, vl);
        fa5 = __riscv_vadd_vv_u32m1(fa5, __riscv_vmerge_vxm_u32m1(z, 1, ma5, vl), vl);
        fb5 = __riscv_vadd_vv_u32m1(fb5, __riscv_vmerge_vxm_u32m1(z, 1, mb5, vl), vl);

        vbool32_t ma6 = __riscv_vmseq_vx_i32m1_b32(va, 6, vl);
        vbool32_t mb6 = __riscv_vmseq_vx_i32m1_b32(vb, 6, vl);
        fa6 = __riscv_vadd_vv_u32m1(fa6, __riscv_vmerge_vxm_u32m1(z, 1, ma6, vl), vl);
        fb6 = __riscv_vadd_vv_u32m1(fb6, __riscv_vmerge_vxm_u32m1(z, 1, mb6, vl), vl);

        vbool32_t ma7 = __riscv_vmseq_vx_i32m1_b32(va, 7, vl);
        vbool32_t mb7 = __riscv_vmseq_vx_i32m1_b32(vb, 7, vl);
        fa7 = __riscv_vadd_vv_u32m1(fa7, __riscv_vmerge_vxm_u32m1(z, 1, ma7, vl), vl);
        fb7 = __riscv_vadd_vv_u32m1(fb7, __riscv_vmerge_vxm_u32m1(z, 1, mb7, vl), vl);

        vbool32_t ma8 = __riscv_vmseq_vx_i32m1_b32(va, 8, vl);
        vbool32_t mb8 = __riscv_vmseq_vx_i32m1_b32(vb, 8, vl);
        fa8 = __riscv_vadd_vv_u32m1(fa8, __riscv_vmerge_vxm_u32m1(z, 1, ma8, vl), vl);
        fb8 = __riscv_vadd_vv_u32m1(fb8, __riscv_vmerge_vxm_u32m1(z, 1, mb8, vl), vl);

        vbool32_t ma9 = __riscv_vmseq_vx_i32m1_b32(va, 9, vl);
        vbool32_t mb9 = __riscv_vmseq_vx_i32m1_b32(vb, 9, vl);
        fa9 = __riscv_vadd_vv_u32m1(fa9, __riscv_vmerge_vxm_u32m1(z, 1, ma9, vl), vl);
        fb9 = __riscv_vadd_vv_u32m1(fb9, __riscv_vmerge_vxm_u32m1(z, 1, mb9, vl), vl);

        i += (int)vl;
    }

    __riscv_vsetvl_e32m1(vlmax);
    vuint32m1_t red_init = __riscv_vmv_v_x_u32m1(0, vlmax);
    vuint32m1_t red_exact = __riscv_vredsum_vs_u32m1_u32m1(exact_acc, red_init, vlmax);
    int exact = (int)__riscv_vmv_x_s_u32m1_u32(red_exact);

    freq_a[0] = (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(fa0, red_init, vlmax));
    freq_a[1] = (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(fa1, red_init, vlmax));
    freq_a[2] = (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(fa2, red_init, vlmax));
    freq_a[3] = (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(fa3, red_init, vlmax));
    freq_a[4] = (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(fa4, red_init, vlmax));
    freq_a[5] = (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(fa5, red_init, vlmax));
    freq_a[6] = (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(fa6, red_init, vlmax));
    freq_a[7] = (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(fa7, red_init, vlmax));
    freq_a[8] = (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(fa8, red_init, vlmax));
    freq_a[9] = (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(fa9, red_init, vlmax));

    freq_b[0] = (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(fb0, red_init, vlmax));
    freq_b[1] = (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(fb1, red_init, vlmax));
    freq_b[2] = (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(fb2, red_init, vlmax));
    freq_b[3] = (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(fb3, red_init, vlmax));
    freq_b[4] = (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(fb4, red_init, vlmax));
    freq_b[5] = (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(fb5, red_init, vlmax));
    freq_b[6] = (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(fb6, red_init, vlmax));
    freq_b[7] = (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(fb7, red_init, vlmax));
    freq_b[8] = (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(fb8, red_init, vlmax));
    freq_b[9] = (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(fb9, red_init, vlmax));

    int penalty = 0;
    for (int d = 0; d < 10; ++d) {
        int ca = freq_a[d];
        int cb = freq_b[d];
        if (ca > 2) {
            penalty += ca - 2;
        }
        if (cb > 2) {
            penalty += cb - 2;
        }
    }

    int partial = 0;
    for (int d = 0; d < 10; ++d) {
        partial += (freq_a[d] < freq_b[d]) ? freq_a[d] : freq_b[d];
    }

    partial -= exact;
    if (partial < 0) {
        partial = 0;
    }

    int score = (-n + 4 * exact) - penalty;
    score += partial;

    if (exact_out) {
        *exact_out = exact;
    }
    if (partial_out) {
        *partial_out = partial;
    }

    return score;
}
