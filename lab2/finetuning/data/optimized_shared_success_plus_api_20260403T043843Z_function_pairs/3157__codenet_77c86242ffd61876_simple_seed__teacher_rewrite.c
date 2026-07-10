/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3157
 * Dataset record id: teacher::codenet_77c86242ffd61876_simple_seed::grounded_direct_v1
 * sample_id: codenet_77c86242ffd61876_simple_seed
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
int max_tax_exclusive(const int *gross, int *net, int n, int x) {
    int i = 0;
    int max_p = 0;
    double denom = 100.0 + (double)x;
    while (i < n) {
        int s = gross[i];
        int p = (int)(s * 100.0 / denom);
        while ((double)(p + 1) < (s + 1) * 100.0 / denom) {
            p++;
        }
        net[i] = p;
        if (p > max_p) {
            max_p = p;
        }
        i++;
    }
    return max_p;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int max_tax_exclusive(const int *gross, int *net, int n, int x)
{
    int max_p = 0;
    if (n <= 0) return 0;

    int64_t d = 100LL + (int64_t)x;
    if (d <= 0) {
        int i = 0;
        double denom = 100.0 + (double)x;
        while (i < n) {
            int s = gross[i];
            int p = (int)(s * 100.0 / denom);
            while ((double)(p + 1) < (s + 1) * 100.0 / denom) {
                p++;
            }
            net[i] = p;
            if (p > max_p) max_p = p;
            i++;
        }
        return max_p;
    }

    int i = 0;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    const vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vmaxv = __riscv_vmv_v_x_i32m1(0, vlmax);

    while (i + (int)vlmax <= n) {
        vint32m1_t vs = __riscv_vle32_v_i32m1((const int32_t *)(gross + i), vlmax);
        vint64m2_t vs64 = __riscv_vwadd_vx_i64m2(vs, 0, vlmax);
        vint64m2_t vnum = __riscv_vmul_vx_i64m2(vs64, 100, vlmax);
        vnum = __riscv_vadd_vx_i64m2(vnum, 99, vlmax);
        vint64m2_t vp64 = __riscv_vdiv_vx_i64m2(vnum, (long)d, vlmax);
        vint32m1_t vp = __riscv_vnclip_wx_i32m1(vp64, 0, 0, vlmax);
        __riscv_vse32_v_i32m1((int32_t *)(net + i), vp, vlmax);
        vmaxv = __riscv_vmax_vv_i32m1(vmaxv, vp, vlmax);
        i += (int)vlmax;
    }

    for (; i < n; ++i) {
        long long num = (long long)gross[i] * 100LL + 99LL;
        int p = (int)(num / d);
        net[i] = p;
        if (p > max_p) max_p = p;
    }

    vint32m1_t vmax_red = __riscv_vredmax_vs_i32m1_i32m1(vmaxv, vzero32, vlmax);
    int max_vec = __riscv_vmv_x_s_i32m1_i32(vmax_red);
    if (max_vec > max_p) max_p = max_vec;
    return max_p;
}
