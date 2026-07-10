/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5751
 * Dataset record id: teacher::codenet_ecb7e38b59ceb078_simple_seed::grounded_direct_v1
 * sample_id: codenet_ecb7e38b59ceb078_simple_seed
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
int isPrime(long long n, const long long *divisors, int count){
    int prime = (n > 1);
    for(int i = 0; i < count; ++i){
        long long d = divisors[i];
        int active = (d >= 2) && (d <= n / d);
        int divisible = active && (n % d == 0);
        prime = prime && !divisible;
    }
    return prime;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int isPrime(long long n, const long long *divisors, int count)
{
    if (n <= 1) return 0;
    if (count <= 0) return 1;

    int i = 0;
    while (i < count) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(count - i));
        const int64_t *base = (const int64_t *)(divisors + i);

        vint64m1_t vd = __riscv_vle64_v_i64m1(base, vl);
        vbool64_t mge2 = __riscv_vmsge_vx_i64m1_b64(vd, 2, vl);

        vint64m1_t vd_safe = __riscv_vmax_vx_i64m1(vd, 1, vl);
        vint64m1_t vn = __riscv_vmv_v_x_i64m1((int64_t)n, vl);
        vint64m1_t vq = __riscv_vdiv_vv_i64m1(vn, vd_safe, vl);

        vbool64_t mle = __riscv_vmsle_vv_i64m1_b64(vd, vq, vl);
        vbool64_t mactive = __riscv_vmand_mm_b64(mge2, mle, vl);

        vint64m1_t vrem = __riscv_vrem_vv_i64m1(vn, vd_safe, vl);
        vbool64_t mzero = __riscv_vmseq_vx_i64m1_b64(vrem, 0, vl);
        vbool64_t mdiv = __riscv_vmand_mm_b64(mactive, mzero, vl);

        if (__riscv_vfirst_m_b64(mdiv, vl) >= 0) return 0;

        i += (int)vl;
    }

    return 1;
}
