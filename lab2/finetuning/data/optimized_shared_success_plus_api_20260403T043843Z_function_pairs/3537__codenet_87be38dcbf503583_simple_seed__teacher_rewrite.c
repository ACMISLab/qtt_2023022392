/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3537
 * Dataset record id: teacher::codenet_87be38dcbf503583_simple_seed::grounded_direct_v1
 * sample_id: codenet_87be38dcbf503583_simple_seed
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
void build_bounds(const int *d, int l, int *cmax, int *cmin, long long *b, long long *c) {
    long long max_sum = 0;
    long long min_sum = 0;
    for (int i = l - 1; i >= 0; --i) {
        int pick_max = 0;
        int pick_min = 0;
        int min_found = 0;
        for (int j = 0; j < 10; ++j) {
            if (cmax[j] > 0) pick_max = j;
            if (!min_found && cmin[j] > 0) { pick_min = j; min_found = 1; }
        }
        max_sum += (long long)pick_max * d[i];
        min_sum += (long long)pick_min * d[i];
        cmax[pick_max] -= 1;
        cmin[pick_min] -= 1;
    }
    *b = max_sum;
    *c = min_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_bounds(const int *d, int l, int *cmax, int *cmin, long long *b, long long *c)
{
    long long max_sum = 0;
    long long min_sum = 0;

    if (l <= 0) {
        *b = 0;
        *c = 0;
        return;
    }

    int use_max[10] = {0};
    int use_min[10] = {0};

    {
        int rem = l;
        for (int j = 9; j >= 1 && rem > 0; --j) {
            int cnt = cmax[j] > 0 ? cmax[j] : 0;
            int u = cnt < rem ? cnt : rem;
            use_max[j] = u;
            rem -= u;
        }
        use_max[0] = rem > 0 ? rem : 0;
    }

    int use_min0_pos = 0;
    int use_min0_extra = 0;
    {
        int rem = l;
        if (cmin[0] > 0) {
            use_min0_pos = cmin[0] < rem ? cmin[0] : rem;
            rem -= use_min0_pos;
        }
        for (int j = 1; j <= 9 && rem > 0; ++j) {
            int cnt = cmin[j] > 0 ? cmin[j] : 0;
            int u = cnt < rem ? cnt : rem;
            use_min[j] = u;
            rem -= u;
        }
        use_min0_extra = rem > 0 ? rem : 0;
        use_min[0] = use_min0_pos + use_min0_extra;
    }

    {
        int idx = l;
        for (int j = 9; j >= 1; --j) {
            int n = use_max[j];
            if (n <= 0) continue;

            const int *p = d + (idx - n);
            int remaining = n;

            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            size_t vl_init = vl;
            vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vl);

            while (remaining > 0) {
                vl = __riscv_vsetvl_e32m1((size_t)remaining);
                vint32m1_t v32 = __riscv_vle32_v_i32m1(p, vl);
                vint64m2_t v64 = __riscv_vsext_vf2_i64m2(v32, vl);
                vsum = __riscv_vadd_vv_i64m2(vsum, v64, vl);
                p += vl;
                remaining -= (int)vl;
            }

            vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, 1);
            vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vsum, vzero64, vl_init);
            long long seg_sum = (long long)__riscv_vmv_x_s_i64m1_i64(vred);
            max_sum += (long long)j * seg_sum;
            idx -= n;
        }

        idx -= use_max[0];
    }

    {
        int idx = l - use_min0_pos;

        for (int j = 1; j <= 9; ++j) {
            int n = use_min[j];
            if (n <= 0) continue;

            const int *p = d + (idx - n);
            int remaining = n;

            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            size_t vl_init = vl;
            vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vl);

            while (remaining > 0) {
                vl = __riscv_vsetvl_e32m1((size_t)remaining);
                vint32m1_t v32 = __riscv_vle32_v_i32m1(p, vl);
                vint64m2_t v64 = __riscv_vsext_vf2_i64m2(v32, vl);
                vsum = __riscv_vadd_vv_i64m2(vsum, v64, vl);
                p += vl;
                remaining -= (int)vl;
            }

            vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, 1);
            vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vsum, vzero64, vl_init);
            long long seg_sum = (long long)__riscv_vmv_x_s_i64m1_i64(vred);
            min_sum += (long long)j * seg_sum;
            idx -= n;
        }

        idx -= use_min0_extra;
    }

    for (int j = 0; j < 10; ++j) {
        cmax[j] -= use_max[j];
        cmin[j] -= use_min[j];
    }

    *b = max_sum;
    *c = min_sum;
}
