/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3943
 * Dataset record id: teacher::codenet_96b298deb7185414_simple_seed::grounded_direct_v1
 * sample_id: codenet_96b298deb7185414_simple_seed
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
int simple_seed_min_sum(const int *x, const int *y, int n, int e) {
    int Min = e;
    for (int i = 0; i < n; ++i) {
        int xi = x[i];
        int yi = y[i];
        long long k = (long long)e - (long long)xi * xi * xi - (long long)yi * yi;
        int candidate = k >= 0 ? (int)(xi + yi + k) : Min;
        Min = candidate < Min ? candidate : Min;
    }
    return Min;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed_min_sum(const int *x, const int *y, int n, int e) {
    int Min = e;
    if (n <= 0) return Min;

    size_t len = (size_t)n;
    size_t vl = __riscv_vsetvl_e32m1((size_t)-1);
    if (len < vl) vl = __riscv_vsetvl_e32m1(len);

    size_t i = 0;
    const vint64m2_t vzero64 = __riscv_vmv_v_x_i64m2(0, vl);
    const vint64m2_t vbig = __riscv_vmv_v_x_i64m2(2147483647LL, vl);
    vint64m2_t vmin = __riscv_vmv_v_x_i64m2((long long)e, vl);
    for (; i + vl <= len; i += vl) {
        vint32m1_t vx32 = __riscv_vle32_v_i32m1((const int32_t *)(x + i), vl);
        vint32m1_t vy32 = __riscv_vle32_v_i32m1((const int32_t *)(y + i), vl);

        vint64m2_t vx64 = __riscv_vwadd_vx_i64m2(vx32, 0, vl);
        vint64m2_t vy64 = __riscv_vwadd_vx_i64m2(vy32, 0, vl);

        vint64m2_t x2 = __riscv_vmul_vv_i64m2(vx64, vx64, vl);
        vint64m2_t x3 = __riscv_vmul_vv_i64m2(x2, vx64, vl);
        vint64m2_t y2 = __riscv_vmul_vv_i64m2(vy64, vy64, vl);

        vint64m2_t k = __riscv_vsub_vv_i64m2(__riscv_vmv_v_x_i64m2((long long)e, vl), x3, vl);
        k = __riscv_vsub_vv_i64m2(k, y2, vl);

        vint64m2_t cand = __riscv_vadd_vv_i64m2(vx64, vy64, vl);
        cand = __riscv_vadd_vv_i64m2(cand, k, vl);

        vbool32_t m_neg = __riscv_vmslt_vv_i64m2_b32(k, vzero64, vl);
        cand = __riscv_vmerge_vvm_i64m2(cand, vbig, m_neg, vl);
        vmin = __riscv_vmin_vv_i64m2(vmin, cand, vl);
    }

    vint64m1_t red =
        __riscv_vredmin_vs_i64m2_i64m1(vmin, __riscv_vmv_v_x_i64m1((long long)e, 1), vl);
    int64_t lane0 = 0;
    __riscv_vse64_v_i64m1(&lane0, red, 1);
    long long min_ll = (long long)lane0;

    for (; i < len; ++i) {
        int xi = x[i];
        int yi = y[i];
        long long k = (long long)e - (long long)xi * xi * xi - (long long)yi * yi;
        if (k >= 0) {
            long long cand = (long long)xi + (long long)yi + k;
            if (cand < min_ll) min_ll = cand;
        }
    }

    return (int)min_ll;
}
