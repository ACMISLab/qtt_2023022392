/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5770
 * Dataset record id: teacher::codenet_ef287967915294ae_simple_seed::grounded_direct_v1
 * sample_id: codenet_ef287967915294ae_simple_seed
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
int is_prime_with_remainders(int n, int *mods, int max_checks) {
    if (n <= 1) return 0;
    if (n == 2) return 1;
    if (n % 2 == 0) return 0;
    int composite = 0;
    int idx = 0;
    for (int d = 3; d <= n / d && idx < max_checks; d += 2, ++idx) {
        int r = n % d;
        *(mods + idx) = r;
        composite += (r == 0);
    }
    return composite == 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int is_prime_with_remainders(int n, int *mods, int max_checks)
{
    if (n <= 1) return 0;
    if (n == 2) return 1;
    if ((n & 1) == 0) return 0;

    int limit = (int)__builtin_sqrt((double)n);
    while ((long long)(limit + 1) * (long long)(limit + 1) <= (long long)n) ++limit;
    while ((long long)limit * (long long)limit > (long long)n) --limit;

    int total_div = 0;
    if (limit >= 3) {
        total_div = ((limit - 3) >> 1) + 1;
    }

    int checks = max_checks;
    if (checks > total_div) checks = total_div;
    if (checks <= 0) return 1;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)checks);
    vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    int idx = 0;
    int d_base = 3;

    for (; idx + (int)vlmax <= checks; idx += (int)vlmax, d_base += (int)vlmax * 2) {
        size_t vl = vlmax;
        vuint32m1_t vid_u = __riscv_vid_v_u32m1(vl);
        vint32m1_t vid = __riscv_vreinterpret_v_u32m1_i32m1(vid_u);
        vint32m1_t vd = __riscv_vadd_vx_i32m1(__riscv_vmul_vx_i32m1(vid, 2, vl), d_base, vl);

        vint32m1_t vn = __riscv_vmv_v_x_i32m1(n, vl);
        vint32m1_t vr = __riscv_vrem_vv_i32m1(vn, vd, vl);
        __riscv_vse32_v_i32m1((int32_t *)mods + idx, vr, vl);

        vbool32_t meq0 = __riscv_vmseq_vx_i32m1_b32(vr, 0, vl);
        vcnt = __riscv_vadd_vv_i32m1(vcnt, __riscv_vmerge_vxm_i32m1(vzero, 1, meq0, vl), vl);
    }

    vint32m1_t vred =
        __riscv_vredsum_vs_i32m1_i32m1(vcnt, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
    int composite = (int)__riscv_vmv_x_s_i32m1_i32(vred);

    for (; idx < checks; ++idx, d_base += 2) {
        int r = n % d_base;
        mods[idx] = r;
        composite += (r == 0);
    }

    return composite == 0;
}
