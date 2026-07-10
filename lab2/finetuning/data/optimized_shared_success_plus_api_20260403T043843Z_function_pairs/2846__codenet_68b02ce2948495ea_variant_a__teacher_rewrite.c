/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2846
 * Dataset record id: teacher::codenet_68b02ce2948495ea_variant_a::grounded_direct_v1
 * sample_id: codenet_68b02ce2948495ea_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
 * profile_bucket: vec1d_fp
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
int recompute_strided_centers(const float *observations, const int *labels, int n, int stride, float *centers, int *counts, float *sums, int k, float min_shift) {
    int changed = 0;

    for (int i = 0; i < k; ++i) {
        sums[i] = 0.0f;
        counts[i] = 0;
    }

    for (int j = 0; j < n; ++j) {
        int c = labels[j];
        if (c >= 0 && c < k) {
            sums[c] += observations[j * stride];
            counts[c] += 1;
        }
    }

    for (int i = 0; i < k; ++i) {
        if (counts[i] > 0) {
            float updated = sums[i] / (float)counts[i];
            float diff = updated - centers[i];
            if (diff < 0.0f) {
                diff = -diff;
            }
            if (diff >= min_shift) {
                centers[i] = updated;
                changed += 1;
            }
        }
    }

    return changed;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int recompute_strided_centers(const float *observations, const int *labels, int n, int stride, float *centers, int *counts, float *sums, int k, float min_shift)
{
    for (int i = 0; i < k; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(k - i));
        vfloat32m1_t vzero_f = __riscv_vfmv_v_f_f32m1(0.0f, vl);
        vint32m1_t vzero_i = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_f32m1(sums + i, vzero_f, vl);
        __riscv_vse32_v_i32m1((int32_t *)(counts + i), vzero_i, vl);
        i += (int)vl;
    }

    const float *obs_ptr = observations;
    for (int j = 0; j < n; ++j, obs_ptr += stride) {
        int c = labels[j];
        if ((unsigned)c < (unsigned)k) {
            sums[c] += obs_ptr[0];
            counts[c] += 1;
        }
    }

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vchanged = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < k; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(k - i));

        vfloat32m1_t vs = __riscv_vle32_v_f32m1(sums + i, vl);
        vint32m1_t vc = __riscv_vle32_v_i32m1((const int32_t *)(counts + i), vl);
        vbool32_t m_cnt = __riscv_vmsgt_vx_i32m1_b32(vc, 0, vl);

        vfloat32m1_t vcf = __riscv_vfcvt_f_x_v_f32m1(vc, vl);
        vfloat32m1_t vupd = __riscv_vfdiv_vv_f32m1(vs, vcf, vl);

        vfloat32m1_t vcent = __riscv_vle32_v_f32m1(centers + i, vl);
        vfloat32m1_t vdiff = __riscv_vfsub_vv_f32m1(vupd, vcent, vl);
        vfloat32m1_t vabs = __riscv_vfabs_v_f32m1(vdiff, vl);
        vbool32_t m_shift = __riscv_vmfge_vf_f32m1_b32(vabs, min_shift, vl);
        vbool32_t m_upd = __riscv_vmand_mm_b32(m_cnt, m_shift, vl);

        __riscv_vse32_v_f32m1_m(m_upd, centers + i, vupd, vl);
        vchanged = __riscv_vadd_vx_i32m1_m(m_upd, vchanged, 1, vl);

        i += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, 1);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vchanged, vzero, vlmax);
    int changed = __riscv_vmv_x_s_i32m1_i32(vred);
    return changed;
}
