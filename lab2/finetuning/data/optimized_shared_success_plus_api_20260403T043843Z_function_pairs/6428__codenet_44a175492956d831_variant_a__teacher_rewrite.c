/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6428
 * Dataset record id: teacher::codenet_44a175492956d831_variant_a::minimal_main_loop_v1
 * sample_id: codenet_44a175492956d831_variant_a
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
int build_strided_candidate_prefix(const int *signal, int maxn, int step, int bias, int *candidate, int *prefix) {
    int i, base, mult;

    if (!signal || !candidate || !prefix || maxn < 0) {
        return 0;
    }
    if (step <= 0) {
        step = 1;
    }

    candidate[0] = 0;
    if (maxn >= 1) {
        candidate[1] = 0;
    }
    for (i = 2; i <= maxn; ++i) {
        candidate[i] = (signal[i] > bias) ? 1 : 0;
    }

    for (base = 2; base * base <= maxn; ++base) {
        if (candidate[base] == 0) {
            continue;
        }
        for (mult = base; mult <= maxn / base; ++mult) {
            int idx = base * mult;
            if (candidate[idx] == 0) {
                continue;
            }

            if ((mult % step) == 0 || signal[idx] <= signal[base]) {
                candidate[idx] = 0;
            } else if (idx + step <= maxn && signal[idx + step] < signal[idx]) {
                candidate[idx + step] = 0;
            }
        }
    }

    prefix[0] = candidate[0];
    for (i = 1; i <= maxn; ++i) {
        int add = candidate[i];
        if (i >= step && (i % step) == 0 && signal[i] > signal[i - step]) {
            add += 1;
        }
        prefix[i] = prefix[i - 1] + add;
    }

    return prefix[maxn];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_strided_candidate_prefix(const int *signal, int maxn, int step, int bias, int *candidate, int *prefix)
{
    int i, base, mult;

    if (!signal || !candidate || !prefix || maxn < 0) {
        return 0;
    }
    if (step <= 0) {
        step = 1;
    }

    candidate[0] = 0;
    if (maxn >= 1) {
        candidate[1] = 0;
    }

    for (i = 2; i <= maxn; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(maxn - i + 1));
        vint32m1_t vs = __riscv_vle32_v_i32m1((const int32_t *)(signal + i), vl);
        vbool32_t m = __riscv_vmsgt_vx_i32m1_b32(vs, bias, vl);
        vint32m1_t vc = __riscv_vmv_v_x_i32m1(0, vl);
        vc = __riscv_vadd_vx_i32m1_m(m, vc, 1, vl);
        __riscv_vse32_v_i32m1((int32_t *)(candidate + i), vc, vl);
        i += (int)vl;
    }

    for (base = 2; base * base <= maxn; ++base) {
        if (candidate[base] == 0) {
            continue;
        }
        for (mult = base; mult <= maxn / base; ++mult) {
            int idx = base * mult;
            if (candidate[idx] == 0) {
                continue;
            }

            if ((mult % step) == 0 || signal[idx] <= signal[base]) {
                candidate[idx] = 0;
            } else if (idx + step <= maxn && signal[idx + step] < signal[idx]) {
                candidate[idx + step] = 0;
            }
        }
    }

    prefix[0] = candidate[0];
    for (i = 1; i <= maxn; ++i) {
        int add = candidate[i];
        if (i >= step && (i % step) == 0 && signal[i] > signal[i - step]) {
            add += 1;
        }
        prefix[i] = prefix[i - 1] + add;
    }

    return prefix[maxn];
}
