/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1383
 * Dataset record id: teacher::codenet_318d2be33a41c64f_variant_a::grounded_direct_v1
 * sample_id: codenet_318d2be33a41c64f_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int reduce_stride_prime_score(const int *data, int n, int stride)
{
    if (data == 0 || n <= 0 || stride <= 0) return 0;

    int score = 0;
    for (int idx = 0; idx < n; idx += stride) {
        int v = *(data + idx);
        if (v < 2) {
            if (v < 0) score += -v;
            continue;
        }

        int prime = 1;
        for (int d = 2; d <= v / d; ++d) {
            if (v % d == 0) {
                prime = 0;
                break;
            }
        }

        if (prime) {
            score += v;
        } else if ((idx & 1) == 0) {
            score -= v;
        }
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_stride_prime_score(const int *data, int n, int stride)
{
    if (data == 0 || n <= 0 || stride <= 0) return 0;

    int count = (n - 1) / stride + 1;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    const int32_t *src = (const int32_t *)data;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
        vint32m1_t v = __riscv_vlse32_v_i32m1(src + (ptrdiff_t)i * (ptrdiff_t)stride, byte_stride, vl);

        vbool32_t ge2 = __riscv_vmsge_vx_i32m1_b32(v, 2, vl);
        vbool32_t prime = ge2;

        vint32m1_t vmax_vec = __riscv_vredmax_vs_i32m1_i32m1(v, v, vl);
        int max_v = __riscv_vmv_x_s_i32m1_i32(vmax_vec);

        if (max_v >= 4) {
            for (int d = 2; (long long)d * (long long)d <= (long long)max_v; ++d) {
                int dd = d * d;
                vbool32_t ge_dd = __riscv_vmsge_vx_i32m1_b32(v, dd, vl);
                vbool32_t check = __riscv_vmand_mm_b32(prime, ge_dd, vl);

                vint32m1_t rem = __riscv_vrem_vx_i32m1(v, d, vl);
                vbool32_t div0 = __riscv_vmseq_vx_i32m1_b32(rem, 0, vl);

                vbool32_t hit = __riscv_vmand_mm_b32(check, div0, vl);
                prime = __riscv_vmand_mm_b32(prime, __riscv_vmnot_m_b32(hit, vl), vl);
            }
        }

        vint32m1_t contrib = __riscv_vmv_v_x_i32m1(0, vl);

        vbool32_t neg = __riscv_vmslt_vx_i32m1_b32(v, 0, vl);
        contrib = __riscv_vmerge_vvm_i32m1(contrib, __riscv_vneg_v_i32m1(v, vl), neg, vl);

        contrib = __riscv_vmerge_vvm_i32m1(contrib, v, prime, vl);

        vbool32_t comp = __riscv_vmand_mm_b32(ge2, __riscv_vmnot_m_b32(prime, vl), vl);
        if ((stride & 1) != 0) {
            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t k = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
            vuint32m1_t par = __riscv_vand_vx_u32m1(k, 1u, vl);
            vbool32_t even_k = __riscv_vmseq_vx_u32m1_b32(par, 0u, vl);
            comp = __riscv_vmand_mm_b32(comp, even_k, vl);
        }

        contrib = __riscv_vmerge_vvm_i32m1(contrib, __riscv_vneg_v_i32m1(v, vl), comp, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, contrib, vl);

        i += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vsum);
}
