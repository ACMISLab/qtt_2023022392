/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6163
 * Dataset record id: teacher::codenet_96ce22cca8ddad63_simple_seed::whitelist_strict_v1
 * sample_id: codenet_96ce22cca8ddad63_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
void simple_seed_snuke_step_fp(int n, int d,
                              const double *restrict snuke_table,
                              double *restrict mn_io,
                              double *restrict out_s,
                              float *restrict out_ok) {
    double mn = *mn_io;
    const double s0 = snuke_table[n];
    mn = (s0 < mn) ? s0 : mn;
    *mn_io = mn;

    int alive = 1;
    for (int i = 9; i >= 0; --i) {
        const int m = n + (i - 9) * d;
        const double s = snuke_table[m];
        alive = alive && (s <= mn);
        out_s[9 - i] = alive ? s : 0.0;
        out_ok[9 - i] = alive ? 1.0f : 0.0f;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed_snuke_step_fp(int n, int d,
                              const double *restrict snuke_table,
                              double *restrict mn_io,
                              double *restrict out_s,
                              float *restrict out_ok)
{
    double mn = *mn_io;
    const double s0 = snuke_table[n];
    mn = (s0 < mn) ? s0 : mn;
    *mn_io = mn;

    const ptrdiff_t stride_bytes = (ptrdiff_t)(-d) * (ptrdiff_t)sizeof(double);
    const size_t vl = __riscv_vsetvl_e64m8(10);

    const vfloat64m8_t vs = __riscv_vlse64_v_f64m8(&snuke_table[n], stride_bytes, vl);
    const vbool8_t ok_mask = __riscv_vmfle_vf_f64m8_b8(vs, mn, vl);
    const vbool8_t fail_mask = __riscv_vmnot_m_b8(ok_mask, vl);

    long fail_idx = __riscv_vfirst_m_b8(fail_mask, vl);
    if (fail_idx < 0) {
        fail_idx = 10;
    }

    const vuint64m8_t vid = __riscv_vid_v_u64m8(vl);
    const vbool8_t alive_mask = __riscv_vmsltu_vx_u64m8_b8(vid, (uint64_t)fail_idx, vl);

    const vfloat64m8_t vzero_f64 = __riscv_vfmv_v_f_f64m8(0.0, vl);
    const vfloat64m8_t vout_s = __riscv_vmerge_vvm_f64m8(vzero_f64, vs, alive_mask, vl);
    __riscv_vse64_v_f64m8(out_s, vout_s, vl);

    const size_t vl32 = __riscv_vsetvl_e32m4(10);
    const vuint32m4_t vzero_u32 = __riscv_vmv_v_x_u32m4(0u, vl32);
    const vuint32m4_t vone_u32 = __riscv_vmerge_vxm_u32m4(vzero_u32, 1u, alive_mask, vl32);
    const vfloat32m4_t vok = __riscv_vfcvt_f_xu_v_f32m4(vone_u32, vl32);
    __riscv_vse32_v_f32m4(out_ok, vok, vl32);
}
