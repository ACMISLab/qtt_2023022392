/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0240
 * Dataset record id: seed_258_codenet_snippet_cded29a5f98861da
 * sample_id: seed_258_codenet_snippet_cded29a5f98861da
 * split: train
 * source: project_codenet_fp16_reverse_last300_seed_dir
 * source_origin: project_codenet_cpp1000_fp16acc32_seed_files_reverse_last300
 * profile_bucket: 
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
int seed_fn_258_codenet_snip(const _Float16 *restrict a, int n, int lc) {
    int flag = 0;
    for (int i = 0; i < n; ++i) {
        float ai = (float)a[i];
        if (ai == 0.0f) {
            continue;
        }
        int temp = (int)((float)lc / ai);
        if ((temp & 1) == 0) {
            flag = 1;
            break;
        }
    }
    return flag;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int seed_fn_258_codenet_snip(const _Float16 *restrict a, int n, int lc) {
    if (n <= 0) {
        return 0;
    }

    const float lc_f = (float)lc;
    size_t i = 0;
    while (i < (size_t)n) {
        size_t vl = __riscv_vsetvl_e16m1((size_t)n - i);
        vfloat16m1_t ah = __riscv_vle16_v_f16m1(a + i, vl);
        vfloat32m2_t af = __riscv_vfwcvt_f_f_v_f32m2(ah, vl);

        vbool16_t mnz = __riscv_vmfne_vf_f32m2_b16(af, 0.0f, vl);
        vfloat32m2_t vlc = __riscv_vfmv_v_f_f32m2(lc_f, vl);
        vfloat32m2_t q = __riscv_vfdiv_vv_f32m2_m(mnz, vlc, af, vl);

        vint32m2_t temp = __riscv_vfcvt_rtz_x_f_v_i32m2(q, vl);
        vint32m2_t and1 = __riscv_vand_vx_i32m2(temp, 1, vl);
        vbool16_t meven = __riscv_vmseq_vx_i32m2_b16(and1, 0, vl);
        vbool16_t mmatch = __riscv_vmand_mm_b16(mnz, meven, vl);

        long first = __riscv_vfirst_m_b16(mmatch, vl);
        if (first >= 0) {
            return 1;
        }

        i += vl;
    }
    return 0;
}
