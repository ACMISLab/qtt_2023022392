/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5685
 * Dataset record id: teacher::codenet_e78016768d3b7c3e_simple_seed::grounded_direct_v1
 * sample_id: codenet_e78016768d3b7c3e_simple_seed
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
void modpow_step_array(long long *x, long long *b, long long *res, int n, long long mod) {
    int i = 0;
    while (i < n) {
        long long xi = x[i] % mod;
        long long ri = res[i] % mod;
        if (b[i] & 1LL) {
            ri = (ri * xi) % mod;
        }
        res[i] = ri;
        x[i] = (xi * xi) % mod;
        b[i] >>= 1;
        ++i;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void modpow_step_array(long long *x, long long *b, long long *res, int n, long long mod)
{
    if (n <= 0) return;

    const int64_t imod = (int64_t)mod;

    size_t i = 0;
    size_t n_u = (size_t)n;
    while (i < n_u) {
        size_t vl = __riscv_vsetvl_e64m1(n_u - i);

        vint64m1_t vx =
            __riscv_vle64_v_i64m1((const int64_t *)(const void *)(x + i), vl);
        vint64m1_t vb =
            __riscv_vle64_v_i64m1((const int64_t *)(const void *)(b + i), vl);
        vint64m1_t vr =
            __riscv_vle64_v_i64m1((const int64_t *)(const void *)(res + i), vl);

        vx = __riscv_vrem_vx_i64m1(vx, imod, vl);
        vr = __riscv_vrem_vx_i64m1(vr, imod, vl);

        vint64m1_t vodd = __riscv_vand_vx_i64m1(vb, 1, vl);
        vbool64_t mask = __riscv_vmsne_vx_i64m1_b64(vodd, 0, vl);

        vint64m1_t vprod = __riscv_vmul_vv_i64m1(vr, vx, vl);
        vint64m1_t vprod_mod = __riscv_vrem_vx_i64m1(vprod, imod, vl);
        vr = __riscv_vmerge_vvm_i64m1(vr, vprod_mod, mask, vl);

        vint64m1_t vsq = __riscv_vmul_vv_i64m1(vx, vx, vl);
        vx = __riscv_vrem_vx_i64m1(vsq, imod, vl);

        vb = __riscv_vsra_vx_i64m1(vb, 1, vl);

        __riscv_vse64_v_i64m1((int64_t *)(void *)(res + i), vr, vl);
        __riscv_vse64_v_i64m1((int64_t *)(void *)(x + i), vx, vl);
        __riscv_vse64_v_i64m1((int64_t *)(void *)(b + i), vb, vl);

        i += vl;
    }
}
