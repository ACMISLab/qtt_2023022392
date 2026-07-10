/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2625
 * Dataset record id: teacher::codenet_5fabf4d489bcb53c_simple_seed::grounded_direct_v1
 * sample_id: codenet_5fabf4d489bcb53c_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
int trimmed_mean_excluding_min_max(const int *restrict v, int n) {
    if (n <= 2) {
        return 0;
    }

    long long cnt = 0;
    int min_v = v[0];
    int max_v = v[0];

    for (int i = 0; i < n; ++i) {
        int temp = v[i];
        cnt += temp;
        min_v = (temp < min_v) ? temp : min_v;
        max_v = (temp > max_v) ? temp : max_v;
    }

    cnt -= (long long)min_v + (long long)max_v;
    return (int)(cnt / (n - 2));
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int trimmed_mean_excluding_min_max(const int *restrict v, int n)
{
    if (n <= 2) {
        return 0;
    }

    size_t vl = __riscv_vsetvl_e32m1((size_t)n);
    int i = 0;

    vint32m1_t vx0 = __riscv_vle32_v_i32m1((const int32_t *)v, vl);
    vint32m1_t vmin = vx0;
    vint32m1_t vmax = vx0;
    vint64m2_t vsum = __riscv_vsext_vf2_i64m2(vx0, vl);
    i += (int)vl;

    for (; i + (int)vl <= n; i += (int)vl) {
        vint32m1_t vx = __riscv_vle32_v_i32m1((const int32_t *)(v + i), vl);
        vmin = __riscv_vmin_vv_i32m1(vmin, vx, vl);
        vmax = __riscv_vmax_vv_i32m1(vmax, vx, vl);
        vint64m2_t vext = __riscv_vsext_vf2_i64m2(vx, vl);
        vsum = __riscv_vadd_vv_i64m2(vsum, vext, vl);
    }

    long long cnt = 0;
    int min_v = v[0];
    int max_v = v[0];
    {
        vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, 1);
        vint64m1_t vsum_red = __riscv_vredsum_vs_i64m2_i64m1(vsum, vzero64, vl);
        cnt = __riscv_vmv_x_s_i64m1_i64(vsum_red);

        vint32m1_t vmin_init = __riscv_vmv_v_x_i32m1(min_v, vl);
        vint32m1_t vmin_red = __riscv_vredmin_vs_i32m1_i32m1(vmin, vmin_init, vl);
        min_v = __riscv_vmv_x_s_i32m1_i32(vmin_red);

        vint32m1_t vmax_init = __riscv_vmv_v_x_i32m1(max_v, vl);
        vint32m1_t vmax_red = __riscv_vredmax_vs_i32m1_i32m1(vmax, vmax_init, vl);
        max_v = __riscv_vmv_x_s_i32m1_i32(vmax_red);
    }

    for (; i < n; ++i) {
        int t = v[i];
        cnt += (long long)t;
        if (t < min_v) min_v = t;
        if (t > max_v) max_v = t;
    }

    cnt -= (long long)min_v + (long long)max_v;
    return (int)(cnt / (n - 2));
}
