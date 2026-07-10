/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5809
 * Dataset record id: teacher::codenet_f28ef81aebc57028_simple_seed::grounded_direct_v1
 * sample_id: codenet_f28ef81aebc57028_simple_seed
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
void codenet_simple_seed_fp_v1(float *restrict out, const float *restrict in, const int *restrict P, int size, int n) {
    for (int idx = 0; idx < n; ++idx) {
        float fres = in[idx] + 1.0f;
        int res = (int)fres;

        int prime = 1;
        for (int i = 0; i < size; ++i) {
            int pj = P[i];
            long long pjll = (long long)pj;
            int within = (pjll * pjll <= (long long)res);
            prime = prime && (!within || (res % pj != 0));
        }

        out[idx] = prime ? fres : -fres;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void codenet_simple_seed_fp_v1(float *restrict out, const float *restrict in, const int *restrict P, int size, int n)
{
    for (int idx = 0; idx < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - idx));

        vfloat32m1_t vin = __riscv_vle32_v_f32m1(in + idx, vl);
        vfloat32m1_t vfres = __riscv_vfadd_vf_f32m1(vin, 1.0f, vl);
        vint32m1_t vres = __riscv_vfcvt_rtz_x_f_v_i32m1(vfres, vl);

        vint32m1_t vzero_i32 = __riscv_vmv_v_x_i32m1(0, vl);
        vbool32_t prime_mask = __riscv_vmseq_vv_i32m1_b32(vzero_i32, vzero_i32, vl);

        for (int i = 0; i < size; ++i) {
            int pj = P[i];
            long long pj2ll = (long long)pj * (long long)pj;
            if (pj2ll > 2147483647LL) {
                continue;
            }

            int pj2 = (int)pj2ll;
            vbool32_t within = __riscv_vmsge_vx_i32m1_b32(vres, pj2, vl);
            vint32m1_t vrem = __riscv_vrem_vx_i32m1(vres, pj, vl);
            vbool32_t not_div = __riscv_vmsne_vx_i32m1_b32(vrem, 0, vl);
            vbool32_t ok = __riscv_vmor_mm_b32(__riscv_vmnot_m_b32(within, vl), not_div, vl);
            prime_mask = __riscv_vmand_mm_b32(prime_mask, ok, vl);
        }

        vfloat32m1_t vneg = __riscv_vfmul_vf_f32m1(vfres, -1.0f, vl);
        vfloat32m1_t vout = __riscv_vmerge_vvm_f32m1(vneg, vfres, prime_mask, vl);
        __riscv_vse32_v_f32m1(out + idx, vout, vl);

        idx += (int)vl;
    }
}
