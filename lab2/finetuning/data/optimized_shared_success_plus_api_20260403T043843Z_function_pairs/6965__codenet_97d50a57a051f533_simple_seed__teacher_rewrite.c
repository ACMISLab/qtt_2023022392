/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6965
 * Dataset record id: teacher::codenet_97d50a57a051f533_simple_seed::grounded_direct_v1
 * sample_id: codenet_97d50a57a051f533_simple_seed
 * split: val
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int is_sosu(long int x, const long int *divs, int m){
    int is_prime = x >= 2;
    for(int i = 0; i < m; ++i){
        long int d = divs[i];
        is_prime = is_prime & (d <= 1 || d == x || x % d != 0);
    }
    return is_prime;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int is_sosu(long int x, const long int *divs, int m)
{
    if (x < 2) {
        return 0;
    }

    const int64_t *divs64 = (const int64_t *)divs;
    const int64_t x64 = (int64_t)x;
    size_t i = 0;

    while (i < (size_t)m) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)m - i);

        vint64m1_t vd = __riscv_vle64_v_i64m1(divs64 + i, vl);
        vbool64_t small = __riscv_vmsle_vx_i64m1_b64(vd, 1, vl);
        vbool64_t eqx = __riscv_vmseq_vx_i64m1_b64(vd, x64, vl);

        vint64m1_t d_safe = __riscv_vmerge_vxm_i64m1(vd, (int64_t)1, small, vl);
        vint64m1_t vx = __riscv_vmv_v_x_i64m1(x64, vl);
        vint64m1_t vrem = __riscv_vrem_vv_i64m1(vx, d_safe, vl);
        vbool64_t rem_nz = __riscv_vmsne_vx_i64m1_b64(vrem, 0, vl);

        vbool64_t pass = __riscv_vmor_mm_b64(small, eqx, vl);
        pass = __riscv_vmor_mm_b64(pass, rem_nz, vl);
        vbool64_t fail = __riscv_vmnot_m_b64(pass, vl);
        if (__riscv_vfirst_m_b64(fail, vl) >= 0) {
            return 0;
        }

        i += vl;
    }

    return 1;
}
