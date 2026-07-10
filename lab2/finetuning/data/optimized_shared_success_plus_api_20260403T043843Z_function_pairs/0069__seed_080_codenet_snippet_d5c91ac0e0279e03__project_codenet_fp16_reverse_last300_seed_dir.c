/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0069
 * Dataset record id: seed_080_codenet_snippet_d5c91ac0e0279e03
 * sample_id: seed_080_codenet_snippet_d5c91ac0e0279e03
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
long long seed_fn_080_codenet_snip(
    long long n,
    long long max_x,
    const _Float16 *restrict scale_in)
{
    long long d = 0;
    long long p10 = 10;
    long long x = p10 * (n / p10 + 1) - 1;
    float scale = (float)scale_in[0];
    if (scale <= 0.0f) {
        scale = 1.0f;
    }

    float val = 3.402823e38f;
    long long res = x;
    while (x <= max_x) {
        long long t = x;
        float s = 0.0f;
        while (t > 0) {
            s += (float)(t % 10);
            t /= 10;
        }
        if (s > 0.0f) {
            float tmp = ((float)x / s) / scale;
            if (tmp < val) {
                val = tmp;
                res = x;
            }
        }

        ++d;
        if (p10 > max_x / 10) {
            break;
        }
        p10 *= 10;
        x = p10 * (n / p10 + 1) - 1;
    }

    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long seed_fn_080_codenet_snip(
    long long n,
    long long max_x,
    const _Float16 *restrict scale_in)
{
    long long p10 = 10;
    long long x0 = p10 * (n / p10 + 1) - 1;
    float scale = (float)scale_in[0];
    if (scale <= 0.0f) {
        scale = 1.0f;
    }

    // Match scalar semantics: if scale is NaN, no candidate can improve val.
    if (scale != scale) return x0;
    if (x0 > max_x) return x0;

    long long xs[32];
    float x_f[32];
    float s_f[32];
    int count = 0;

    long long x = x0;
    while (x <= max_x && count < 32) {
        xs[count] = x;
        x_f[count] = (float)x;

        long long t = x;
        float s = 0.0f;
        while (t > 0) {
            s += (float)(t % 10);
            t /= 10;
        }
        s_f[count] = s;
        count++;

        if (p10 > max_x / 10) break;
        p10 *= 10;
        x = p10 * (n / p10 + 1) - 1;
    }

    const float val0 = 3.402823e38f;
    float tmp_clamped[32];

    int idx = 0;
    while (idx < count) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - idx));

        vfloat32m1_t vx = __riscv_vle32_v_f32m1(x_f + idx, vl);
        vfloat32m1_t vs = __riscv_vle32_v_f32m1(s_f + idx, vl);

        vfloat32m1_t vtmp = __riscv_vfdiv_vv_f32m1(vx, vs, vl);
        vtmp = __riscv_vfdiv_vf_f32m1(vtmp, scale, vl);

        vbool32_t m_valid = __riscv_vmfgt_vf_f32m1_b32(vs, 0.0f, vl);
        vbool32_t m_lt = __riscv_vmflt_vf_f32m1_b32(vtmp, val0, vl);
        vbool32_t m_sel = __riscv_vmand_mm_b32(m_valid, m_lt, vl);

        vfloat32m1_t vout = __riscv_vfmv_v_f_f32m1(val0, vl);
        vout = __riscv_vmerge_vvm_f32m1(vout, vtmp, m_sel, vl);
        __riscv_vse32_v_f32m1(tmp_clamped + idx, vout, vl);

        idx += (int)vl;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vfloat32m1_t vmin_acc = __riscv_vfmv_v_f_f32m1(val0, vlmax);
    idx = 0;
    while (idx < count) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - idx));
        vfloat32m1_t v = __riscv_vle32_v_f32m1(tmp_clamped + idx, vl);
        vmin_acc = __riscv_vfmin_vv_f32m1(vmin_acc, v, vl);
        idx += (int)vl;
    }

    vfloat32m1_t red = __riscv_vfredmin_vs_f32m1_f32m1(vmin_acc, __riscv_vfmv_v_f_f32m1(val0, vlmax), vlmax);
    float minv = __riscv_vfmv_f_s_f32m1_f32(red);
    if (!(minv < val0)) return x0;

    idx = 0;
    while (idx < count) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - idx));
        vfloat32m1_t v = __riscv_vle32_v_f32m1(tmp_clamped + idx, vl);
        vbool32_t meq = __riscv_vmfeq_vf_f32m1_b32(v, minv, vl);
        long first = __riscv_vfirst_m_b32(meq, vl);
        if (first >= 0) {
            return xs[idx + (int)first];
        }
        idx += (int)vl;
    }

    return x0;
}
