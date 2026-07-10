/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0034
 * Dataset record id: seed_038_codenet_snippet_6bcd59f0d4948dbf
 * sample_id: seed_038_codenet_snippet_6bcd59f0d4948dbf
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
int seed_fn_038_codenet_snip(const _Float16 *restrict H, int N, long long K, long long A, long long B, long long INF) {
    long long num = 0;
    int jg = 0;
    if (A <= 0) return 0;
    for (int i = 0; i < N; i++) {
        float hf = (float)H[i];
        long long hi = (long long)hf;
        long long rem = hi - K * B;
        if (rem <= 0) {
            continue;
        } else {
            num += (rem + A - 1) / A;
            if (num > INF) jg = 1;
        }
    }
    return ((num <= K || jg) ? 1 : 0);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
#include <riscv_vector.h>

int seed_fn_038_codenet_snip(const _Float16 *restrict H, int N, long long K, long long A, long long B, long long INF) {
    if (A <= 0) return 0;

    const long long kB = K * B;
    long long num = 0;

    int i = 0;
    if (N > 0) {
        size_t vlmax = __riscv_vsetvl_e64m2((size_t)N);
        vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);

        while (i < N) {
            size_t remaining = (size_t)(N - i);
            size_t vl = __riscv_vsetvl_e64m2(remaining);

            vfloat16mf2_t h_f16 = __riscv_vle16_v_f16mf2(H + i, vl);
            vfloat32m1_t h_f32 = __riscv_vfwcvt_f_f_v_f32m1(h_f16, vl);
            vint32m1_t h_i32 = __riscv_vfcvt_rtz_x_f_v_i32m1(h_f32, vl);
            vint64m2_t h_i64 = __riscv_vsext_vf2_i64m2(h_i32, vl);

            vint64m2_t rem = __riscv_vsub_vx_i64m2(h_i64, kB, vl);
            vbool32_t m_pos = __riscv_vmsgt_vx_i64m2_b32(rem, 0, vl);

            vint64m2_t tmp = __riscv_vadd_vx_i64m2(rem, A - 1, vl);
            vint64m2_t q = __riscv_vdiv_vx_i64m2(tmp, A, vl);
            q = __riscv_vmerge_vxm_i64m2(q, 0, m_pos, vl);

            vsum = __riscv_vadd_vv_i64m2(vsum, q, vl);
            i += (int)vl;
        }

        size_t vlr = __riscv_vsetvl_e64m2(vlmax);
        vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vsum, __riscv_vmv_v_x_i64m1(0, vlr), vlr);
        num = __riscv_vmv_x_s_i64m1_i64(red);
    }

    int jg = (num > INF);
    return ((num <= K || jg) ? 1 : 0);
}
