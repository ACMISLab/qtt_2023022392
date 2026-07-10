/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6042
 * Dataset record id: teacher::codenet_3c95ee3dd90e5787_simple_seed::whitelist_strict_v1
 * sample_id: codenet_3c95ee3dd90e5787_simple_seed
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
void simple_seed_transform(const int *input, int *output, int n){
    int idx = 0;
    while (idx < n) {
        int e = input[idx];
        int ret = e;
        int z = 0;
        while ((long long)z * z * z <= e) {
            int e2 = e - z * z * z;
            int i = 0;
            while ((long long)i * i <= e2) {
                i++;
            }
            i--;
            e2 -= i * i;
            int cand = e2 + i + z;
            ret = cand < ret ? cand : ret;
            z++;
        }
        output[idx] = ret;
        idx++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed_transform(const int *input, int *output, int n)
{
    if (n <= 0) {
        return;
    }

    const int32_t *in = (const int32_t *)input;
    int32_t *out = (int32_t *)output;

    int idx = 0;
    while (idx < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - idx));
        vint32m1_t ve = __riscv_vle32_v_i32m1(in + idx, vl);

        vint32m1_t vret = ve;
        const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

        for (int z = 0;; ++z) {
            const int64_t z3_64 = (int64_t)z * (int64_t)z * (int64_t)z;
            if (z3_64 > 2147483647LL) {
                break;
            }
            const int32_t z3 = (int32_t)z3_64;

            vbool32_t active = __riscv_vmsge_vx_i32m1_b32(ve, z3, vl);
            if (__riscv_vfirst_m_b32(active, vl) < 0) {
                break;
            }

            vint32m1_t ve2 = __riscv_vsub_vx_i32m1(ve, z3, vl);
            ve2 = __riscv_vmax_vx_i32m1(ve2, 0, vl);
            vfloat64m2_t ve2f = __riscv_vfwcvt_f_x_v_f64m2(ve2, vl);
            vfloat64m2_t vsqrt = __riscv_vfsqrt_v_f64m2(ve2f, vl);
            vint32m1_t vi = __riscv_vfncvt_rtz_x_f_w_i32m1(vsqrt, vl);

            vint32m1_t vi2 = __riscv_vmul_vv_i32m1(vi, vi, vl);
            vint32m1_t vrem = __riscv_vsub_vv_i32m1(ve2, vi2, vl);

            vint32m1_t vcand = __riscv_vadd_vv_i32m1(vrem, vi, vl);
            vcand = __riscv_vadd_vx_i32m1(vcand, z, vl);

            vret = __riscv_vmin_vv_i32m1_m(active, vret, vcand, vl);
        }

        __riscv_vse32_v_i32m1(out + idx, vret, vl);
        idx += (int)vl;
    }
}
