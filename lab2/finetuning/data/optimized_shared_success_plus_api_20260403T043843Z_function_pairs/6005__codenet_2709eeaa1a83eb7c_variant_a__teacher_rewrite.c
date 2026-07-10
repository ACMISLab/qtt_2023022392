/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6005
 * Dataset record id: teacher::codenet_2709eeaa1a83eb7c_variant_a::whitelist_strict_v1
 * sample_id: codenet_2709eeaa1a83eb7c_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int prune_by_stride_dominance(const int *step, const int *values, int n, int *alive, long long *alive_sum)
{
    if (!step || !values || !alive || n <= 0) {
        if (alive_sum) {
            *alive_sum = 0;
        }
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        alive[i] = 1;
    }

    for (int i = 0; i < n; ++i) {
        if (alive[i] == 0) {
            continue;
        }

        int s = step[i];
        if (s < 2) {
            continue;
        }

        int base = values[i];
        for (int j = i + s; j < n; j += s) {
            if (values[j] <= base) {
                *(alive + j) = 0;
            }
        }
    }

    int kept = 0;
    long long sum = 0;
    for (int i = 0; i < n; ++i) {
        if (alive[i]) {
            ++kept;
            sum += (long long)values[i];
        }
    }

    if (alive_sum) {
        *alive_sum = sum;
    }
    return kept;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int prune_by_stride_dominance(const int *step, const int *values, int n, int *alive, long long *alive_sum)
{
    if (!step || !values || !alive || n <= 0) {
        if (alive_sum) {
            *alive_sum = 0;
        }
        return 0;
    }

    size_t nsz = (size_t)n;
    for (size_t idx = 0; idx < nsz;) {
        size_t vl = __riscv_vsetvl_e32m1(nsz - idx);
        __riscv_vse32_v_i32m1((int32_t *)alive + idx, __riscv_vmv_v_x_i32m1(1, vl), vl);
        idx += vl;
    }

    for (int i = 0; i < n; ++i) {
        if (alive[i] == 0) {
            continue;
        }
        int s = step[i];
        if (s < 2) {
            continue;
        }

        int j = i + s;
        if (j >= n) {
            continue;
        }

        int base = values[i];
        ptrdiff_t stride_bytes = (ptrdiff_t)s * (ptrdiff_t)sizeof(int32_t);

        while (j < n) {
            size_t rem = (size_t)(n - j);
            size_t cnt = (rem + (size_t)s - 1) / (size_t)s;
            size_t vl = __riscv_vsetvl_e32m1(cnt);

            const int32_t *vptr = (const int32_t *)values + (size_t)j;
            vint32m1_t vvals = __riscv_vlse32_v_i32m1(vptr, stride_bytes, vl);
            vbool32_t m = __riscv_vmsle_vx_i32m1_b32(vvals, base, vl);

            int32_t *aptr = (int32_t *)alive + (size_t)j;
            __riscv_vsse32_v_i32m1_m(m, aptr, stride_bytes, __riscv_vmv_v_x_i32m1(0, vl), vl);

            j += (int)(vl * (size_t)s);
        }
    }

    size_t vlmax = __riscv_vsetvl_e32m1(nsz);
    vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);

    for (size_t idx = 0; idx < nsz;) {
        size_t vl = __riscv_vsetvl_e32m1(nsz - idx);
        vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)alive + idx, vl);
        vbool32_t m = __riscv_vmsne_vx_i32m1_b32(va, 0, vl);

        vcnt = __riscv_vadd_vx_i32m1_m(m, vcnt, 1, vl);

        if (alive_sum) {
            vint32m1_t vv = __riscv_vle32_v_i32m1((const int32_t *)values + idx, vl);
            vint64m2_t vw = __riscv_vwadd_vx_i64m2(vv, 0, vl);
            vsum = __riscv_vadd_vv_i64m2_m(m, vsum, vw, vl);
        }

        idx += vl;
    }

    vint32m1_t vcnt_red = __riscv_vredsum_vs_i32m1_i32m1(vcnt, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
    int kept = __riscv_vmv_x_s_i32m1_i32(vcnt_red);

    if (alive_sum) {
        vint64m1_t vsum_red = __riscv_vredsum_vs_i64m2_i64m1(vsum, __riscv_vmv_v_x_i64m1(0, vlmax), vlmax);
        *alive_sum = (long long)__riscv_vmv_x_s_i64m1_i64(vsum_red);
    }

    return kept;
}
