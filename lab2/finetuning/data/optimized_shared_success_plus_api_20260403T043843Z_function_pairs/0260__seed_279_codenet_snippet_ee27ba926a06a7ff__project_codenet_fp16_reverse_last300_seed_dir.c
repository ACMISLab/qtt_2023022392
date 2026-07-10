/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0260
 * Dataset record id: seed_279_codenet_snippet_ee27ba926a06a7ff
 * sample_id: seed_279_codenet_snippet_ee27ba926a06a7ff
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
int seed_fn_279_codenet_snip(const _Float16 *restrict arr, int n, int k, float mid)
{
    int cut = 0;
    for (int i = 0; i < n; ++i) {
        float x = (float)arr[i];
        float q = x / mid;
        int c = (int)q;
        if ((float)c < q) {
            c += 1;
        }
        cut += c - 1;
        if (cut > k) {
            return 0;
        }
    }
    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int seed_fn_279_codenet_snip(const _Float16 *restrict arr, int n, int k, float mid)
{
    if (n <= 0) {
        return 1;
    }

    size_t N = (size_t)n;
    size_t i = 0;

    size_t vlmax = __riscv_vsetvl_e16m1(N);
    vint64m4_t vacc = __riscv_vmv_v_x_i64m4(0, vlmax);

    while (i < N) {
        size_t vl = __riscv_vsetvl_e16m1(N - i);

        vfloat16m1_t v16 = __riscv_vle16_v_f16m1(arr + i, vl);
        vfloat32m2_t x = __riscv_vfwcvt_f_f_v_f32m2(v16, vl);
        vfloat32m2_t q = __riscv_vfdiv_vf_f32m2(x, mid, vl);

        vint32m2_t c = __riscv_vfcvt_rtz_x_f_v_i32m2(q, vl);
        vfloat32m2_t cf = __riscv_vfcvt_f_x_v_f32m2(c, vl);
        vbool16_t inc = __riscv_vmflt_vv_f32m2_b16(cf, q, vl);
        c = __riscv_vadd_vx_i32m2_m(inc, c, 1, vl);

        vint32m2_t cm1 = __riscv_vsub_vx_i32m2(c, 1, vl);
        vint64m4_t contrib = __riscv_vwadd_vx_i64m4(cm1, 0, vl);
        vacc = __riscv_vadd_vv_i64m4(vacc, contrib, vl);

        i += vl;
    }

    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vsum = __riscv_vredsum_vs_i64m4_i64m1(vacc, vzero, vlmax);
    long long cut = __riscv_vmv_x_s_i64m1_i64(vsum);
    return (cut > (long long)k) ? 0 : 1;
}
