/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2798
 * Dataset record id: teacher::codenet_66fbc7b62f6b7f7b_simple_seed::grounded_direct_v1
 * sample_id: codenet_66fbc7b62f6b7f7b_simple_seed
 * split: train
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
int isprime(const int *primes, int primescnt, int n){
    int flg = 0;
    for (int j = 0; j < primescnt; ++j) {
        int p = primes[j];
        flg += (p > 1 && p < n && n % p == 0);
    }
    return (n > 1) && (flg == 0);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int isprime(const int *primes, int primescnt, int n)
{
    if (n <= 1) {
        return 0;
    }
    if (primescnt <= 0) {
        return 1;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)primescnt);
    vint32m1_t vcount = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int j = 0; j < primescnt; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(primescnt - j));

        vint32m1_t vp = __riscv_vle32_v_i32m1((const int32_t *)(primes + j), vl);

        vbool32_t mzero = __riscv_vmseq_vx_i32m1_b32(vp, 0, vl);
        vint32m1_t vden = __riscv_vmerge_vxm_i32m1(vp, 1, mzero, vl);

        vbool32_t mp_gt1 = __riscv_vmsgt_vx_i32m1_b32(vp, 1, vl);
        vbool32_t mp_lt_n = __riscv_vmslt_vx_i32m1_b32(vp, n, vl);
        vbool32_t mcond = __riscv_vmand_mm_b32(mp_gt1, mp_lt_n, vl);

        vint32m1_t vn = __riscv_vmv_v_x_i32m1(n, vl);
        vint32m1_t vrem = __riscv_vrem_vv_i32m1(vn, vden, vl);
        vbool32_t mrem0 = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);
        mcond = __riscv_vmand_mm_b32(mcond, mrem0, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vincr = __riscv_vmerge_vxm_i32m1(vzero, 1, mcond, vl);
        vcount = __riscv_vadd_vv_i32m1(vcount, vincr, vl);

        j += (int)vl;
    }

    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vcount, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
    int32_t flg32 = 0;
    __riscv_vse32_v_i32m1(&flg32, vsum, __riscv_vsetvl_e32m1(1));

    return flg32 == 0;
}
