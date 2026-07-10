/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0189
 * Dataset record id: seed_207_codenet_snippet_71f8fa6d8a140146
 * sample_id: seed_207_codenet_snippet_71f8fa6d8a140146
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
void seed_fn_207_codenet_snip(int *restrict ans, const _Float16 *restrict s, int n) {
    for (int i = 0; i < n; i++) {
        ans[i] = 0;
    }
    int cnt = 0;
    for (int j = 0; j < n; j++) {
        float v = (float)s[j];
        if (v > 0.0f) {
            cnt++;
        } else {
            ans[j] += cnt / 2;
            if (j > 0) {
                ans[j - 1] += (cnt + 1) / 2;
            }
            cnt = 0;
        }
    }
    cnt = 0;
    for (int j = n - 1; j >= 0; j--) {
        float v = (float)s[j];
        if (v <= 0.0f) {
            cnt++;
        } else {
            ans[j] += cnt / 2;
            if (j + 1 < n) {
                ans[j + 1] += (cnt + 1) / 2;
            }
            cnt = 0;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void seed_fn_207_codenet_snip(int *restrict ans, const _Float16 *restrict s, int n) {
    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(n - i));
        vint32m8_t vz = __riscv_vmv_v_x_i32m8(0, vl);
        __riscv_vse32_v_i32m8(ans + i, vz, vl);
        i += (int)vl;
    }

    int cnt = 0;
    for (int j = 0; j < n;) {
        size_t vl = __riscv_vsetvl_e16m4((size_t)(n - j));
        vfloat16m4_t v16 = __riscv_vle16_v_f16m4(s + j, vl);
        vfloat32m8_t v32 = __riscv_vfwcvt_f_f_v_f32m8(v16, vl);
        vbool4_t m_pos = __riscv_vmfgt_vf_f32m8_b4(v32, 0.0f, vl);
        vbool4_t m_nonpos = __riscv_vmnot_m_b4(m_pos, vl);

        long first = __riscv_vfirst_m_b4(m_nonpos, vl);
        if (first < 0) {
            cnt += (int)vl;
            j += (int)vl;
        } else {
            cnt += (int)first;
            int pos = j + (int)first;
            ans[pos] += (cnt >> 1);
            if (pos > 0) {
                ans[pos - 1] += ((cnt + 1) >> 1);
            }
            cnt = 0;
            j = pos + 1;
        }
    }

    cnt = 0;
    for (int j = n - 1; j >= 0;) {
        size_t vl = __riscv_vsetvl_e16m4((size_t)(j + 1));
        ptrdiff_t stride = -(ptrdiff_t)sizeof(_Float16);
        vfloat16m4_t v16 = __riscv_vlse16_v_f16m4(s + j, stride, vl);
        vfloat32m8_t v32 = __riscv_vfwcvt_f_f_v_f32m8(v16, vl);
        vbool4_t m_le0 = __riscv_vmfle_vf_f32m8_b4(v32, 0.0f, vl);
        vbool4_t m_boundary = __riscv_vmnot_m_b4(m_le0, vl);

        long first = __riscv_vfirst_m_b4(m_boundary, vl);
        if (first < 0) {
            cnt += (int)vl;
            j -= (int)vl;
        } else {
            cnt += (int)first;
            int pos = j - (int)first;
            ans[pos] += (cnt >> 1);
            if (pos + 1 < n) {
                ans[pos + 1] += ((cnt + 1) >> 1);
            }
            cnt = 0;
            j = pos - 1;
        }
    }
}
