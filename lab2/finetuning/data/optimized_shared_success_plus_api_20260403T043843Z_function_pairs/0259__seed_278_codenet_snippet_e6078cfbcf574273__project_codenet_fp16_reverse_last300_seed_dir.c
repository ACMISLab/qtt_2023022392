/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0259
 * Dataset record id: seed_278_codenet_snippet_e6078cfbcf574273
 * sample_id: seed_278_codenet_snippet_e6078cfbcf574273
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
int seed_fn_278_codenet_snip(const _Float16 *restrict a, int n, long long k, float mx)
{
    long long cnt = 0;
    for (int i = 0; i < n && cnt <= (long long)n + k; ++i) {
        float x = (float)a[i];
        float q = x / mx;
        long long c = (long long)q;
        if ((float)c < q) {
            c += 1;
        }
        cnt += c;
    }
    return cnt <= (long long)n + k;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int seed_fn_278_codenet_snip(const _Float16 *restrict a, int n, long long k, float mx)
{
    long long limit = (long long)n + k;
    if (n <= 0) {
        return 0LL <= limit;
    }

    int64_t carry = 0;
    size_t vlmax = __riscv_vsetvl_e64m4((size_t)-1);
    vint64m4_t maxv = __riscv_vmv_v_x_i64m4(0, vlmax);

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e16m1((size_t)(n - i));

        vfloat16m1_t a16 = __riscv_vle16_v_f16m1(&a[i], vl);
        vfloat32m2_t x = __riscv_vfwcvt_f_f_v_f32m2(a16, vl);
        vfloat32m2_t q = __riscv_vfdiv_vf_f32m2(x, mx, vl);
        vint64m4_t c = __riscv_vfwcvt_rtz_x_f_v_i64m4(q, vl);
        vfloat32m2_t cf = __riscv_vfncvt_f_x_w_f32m2(c, vl);
        vbool16_t inc = __riscv_vmflt_vv_f32m2_b16(cf, q, vl);
        c = __riscv_vadd_vx_i64m4_m(inc, c, 1, vl);

        vint64m4_t s = c;
        vint64m4_t z = __riscv_vmv_v_x_i64m4(0, vl);
        for (size_t offset = 1; offset < vl; offset <<= 1) {
            vint64m4_t shifted = __riscv_vslideup_vx_i64m4(z, s, offset, vl);
            s = __riscv_vadd_vv_i64m4(s, shifted, vl);
        }
        s = __riscv_vadd_vx_i64m4(s, carry, vl);

        maxv = __riscv_vmax_vv_i64m4(maxv, s, vl);

        vint64m4_t last = __riscv_vslidedown_vx_i64m4(s, vl - 1, vl);
        carry = __riscv_vmv_x_s_i64m4_i64(last);

        i += (int)vl;
    }

    vlmax = __riscv_vsetvl_e64m4((size_t)-1);
    for (size_t offset = vlmax >> 1; offset != 0; offset >>= 1) {
        vint64m4_t shifted = __riscv_vslidedown_vx_i64m4(maxv, offset, vlmax);
        maxv = __riscv_vmax_vv_i64m4(maxv, shifted, vlmax);
    }
    long long max_prefix = (long long)__riscv_vmv_x_s_i64m4_i64(maxv);
    return max_prefix <= limit;
}
