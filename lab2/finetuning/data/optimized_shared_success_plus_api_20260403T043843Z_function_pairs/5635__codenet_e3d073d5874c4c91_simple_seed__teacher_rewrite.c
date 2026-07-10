/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5635
 * Dataset record id: teacher::codenet_e3d073d5874c4c91_simple_seed::grounded_direct_v1
 * sample_id: codenet_e3d073d5874c4c91_simple_seed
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
void modpow_step(long long *res, long long *base, long long *exp, int n, long long mod){
    int i = 0;
    while (i < n) {
        long long r = res[i];
        long long b = base[i] % mod;
        long long e = exp[i];
        long long mul = (r * b) % mod;
        long long bit = e & 1LL;
        res[i] = bit ? mul : r;
        base[i] = (b * b) % mod;
        exp[i] = e >> 1;
        ++i;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void modpow_step(long long *res, long long *base, long long *exp, int n, long long mod)
{
    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));

        vint64m1_t vr = __riscv_vle64_v_i64m1((const int64_t *)(res + i), vl);
        vint64m1_t vbase = __riscv_vle64_v_i64m1((const int64_t *)(base + i), vl);
        vint64m1_t ve = __riscv_vle64_v_i64m1((const int64_t *)(exp + i), vl);

        vint64m1_t vb = __riscv_vrem_vx_i64m1(vbase, (int64_t)mod, vl);

        vint64m1_t vmul = __riscv_vmul_vv_i64m1(vr, vb, vl);
        vmul = __riscv_vrem_vx_i64m1(vmul, (int64_t)mod, vl);

        vint64m1_t vbit = __riscv_vand_vx_i64m1(ve, 1LL, vl);
        vbool64_t mbit = __riscv_vmsne_vx_i64m1_b64(vbit, 0, vl);
        vint64m1_t vres = __riscv_vmerge_vvm_i64m1(vr, vmul, mbit, vl);

        vint64m1_t vb2 = __riscv_vmul_vv_i64m1(vb, vb, vl);
        vb2 = __riscv_vrem_vx_i64m1(vb2, (int64_t)mod, vl);

        vint64m1_t ve2 = __riscv_vsra_vx_i64m1(ve, 1, vl);

        __riscv_vse64_v_i64m1((int64_t *)(res + i), vres, vl);
        __riscv_vse64_v_i64m1((int64_t *)(base + i), vb2, vl);
        __riscv_vse64_v_i64m1((int64_t *)(exp + i), ve2, vl);

        i += (int)vl;
    }
}
