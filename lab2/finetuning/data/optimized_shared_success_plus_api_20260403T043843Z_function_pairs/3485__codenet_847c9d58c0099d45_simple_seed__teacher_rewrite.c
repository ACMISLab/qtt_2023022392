/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3485
 * Dataset record id: teacher::codenet_847c9d58c0099d45_simple_seed::grounded_direct_v1
 * sample_id: codenet_847c9d58c0099d45_simple_seed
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
long long simple_max_scaled_pair_sum(const int *a, const int *b, int n, int x, int y, int s) {
    if (x + y + s == 0) return 0;
    long long ans = 0;
    for (int i = 0; i < n; ++i) {
        int ai = a[i];
        int bi = b[i];
        int na = (100 + x) * ai / 100;
        int nb = (100 + x) * bi / 100;
        int ma = (100 + y) * ai / 100;
        int mb = (100 + y) * bi / 100;
        long long cand = (long long)ma + (long long)mb;
        ans = (na + nb == s && cand > ans) ? cand : ans;
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long simple_max_scaled_pair_sum(const int *a, const int *b, int n, int x, int y, int s)
{
    if (x + y + s == 0) return 0;

    const int32_t kx = (int32_t)(100 + x);
    const int32_t ky = (int32_t)(100 + y);

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint64m2_t vmax = __riscv_vmv_v_x_i64m2(0, vlmax);

    int i = 0;
    for (; i + (int)vlmax <= n; i += (int)vlmax) {
        vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)(a + i), vlmax);
        vint32m1_t vb = __riscv_vle32_v_i32m1((const int32_t *)(b + i), vlmax);

        vint32m1_t na = __riscv_vdiv_vx_i32m1(__riscv_vmul_vx_i32m1(va, kx, vlmax), 100, vlmax);
        vint32m1_t nb = __riscv_vdiv_vx_i32m1(__riscv_vmul_vx_i32m1(vb, kx, vlmax), 100, vlmax);
        vint32m1_t ma = __riscv_vdiv_vx_i32m1(__riscv_vmul_vx_i32m1(va, ky, vlmax), 100, vlmax);
        vint32m1_t mb = __riscv_vdiv_vx_i32m1(__riscv_vmul_vx_i32m1(vb, ky, vlmax), 100, vlmax);

        vint32m1_t sum = __riscv_vadd_vv_i32m1(na, nb, vlmax);
        vbool32_t m = __riscv_vmseq_vx_i32m1_b32(sum, (int32_t)s, vlmax);

        vint64m2_t wma = __riscv_vwadd_vx_i64m2(ma, 0, vlmax);
        vint64m2_t wmb = __riscv_vwadd_vx_i64m2(mb, 0, vlmax);
        vint64m2_t cand = __riscv_vadd_vv_i64m2(wma, wmb, vlmax);

        vmax = __riscv_vmax_vv_i64m2_m(m, vmax, cand, vlmax);
    }

    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vred = __riscv_vredmax_vs_i64m2_i64m1(vmax, vzero, vlmax);
    long long ans = (long long)__riscv_vmv_x_s_i64m1_i64(vred);

    for (; i < n; ++i) {
        int ai = a[i];
        int bi = b[i];
        int na = (int)((100 + x) * ai / 100);
        int nb = (int)((100 + x) * bi / 100);
        int ma = (int)((100 + y) * ai / 100);
        int mb = (int)((100 + y) * bi / 100);
        long long cand = (long long)ma + (long long)mb;
        if (na + nb == s && cand > ans) ans = cand;
    }

    return ans;
}
