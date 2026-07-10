/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4283
 * Dataset record id: teacher::codenet_a47c51ea2f6b16af_variant_a::grounded_direct_v1
 * sample_id: codenet_a47c51ea2f6b16af_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
long long build_parent_jump_features(const int *parent, const int *values, int n, int levels, int *up, long long *level_sum) {
    if (!parent || !values || !up || !level_sum || n <= 0 || levels <= 0) {
        return 0;
    }

    long long total = 0;

    for (int i = 0; i < n; ++i) {
        up[i * levels] = parent[i];
    }

    long long base = 0;
    for (int i = 0; i < n; ++i) {
        int p = up[i * levels];
        if (p >= 0 && p < n && values[i] > values[p]) {
            base += (long long)values[i] - values[p];
        } else {
            base += values[i];
        }
    }
    level_sum[0] = base;
    total += base;

    for (int lv = 1; lv < levels; ++lv) {
        long long acc = 0;
        for (int i = 0; i < n; ++i) {
            int prev = up[i * levels + lv - 1];
            int anc = -1;
            if (prev >= 0 && prev < n) {
                anc = up[prev * levels + lv - 1];
            }
            up[i * levels + lv] = anc;

            if (anc >= 0 && anc < n && ((i + lv) % 3 == 0)) {
                acc += (long long)values[i] - values[anc];
            } else if (prev >= 0 && prev < n) {
                acc += values[prev];
            } else {
                acc += values[i] / 2;
            }
        }
        level_sum[lv] = acc;
        total += acc;
    }

    int last = levels - 1;
    for (int i = 0; i < n; i += 2) {
        int anc = up[i * levels + last];
        if (anc >= 0 && anc < n) {
            total += (long long)values[i] + values[anc];
        } else {
            total -= values[i];
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long build_parent_jump_features(const int *parent, const int *values, int n, int levels, int *up, long long *level_sum)
{
    if (!parent || !values || !up || !level_sum || n <= 0 || levels <= 0) {
        return 0;
    }

    long long total = 0;

    for (int i = 0; i < n; ++i) {
        up[i * levels] = parent[i];
    }

    long long sum_values = 0;
    {
        size_t vl = __riscv_vsetvl_e32m1((size_t)n);
        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vl);

        int i = 0;
        int i_end = n - (n % (int)vl);
        for (; i < i_end; i += (int)vl) {
            vint32m1_t v32 = __riscv_vle32_v_i32m1((const int32_t *)(values + i), vl);
            vint64m2_t v64 = __riscv_vwadd_vx_i64m2(v32, 0, vl);
            vacc = __riscv_vadd_vv_i64m2(vacc, v64, vl);
        }

        vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
        vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vl);
        int64_t tmp_sum;
        __riscv_vse64_v_i64m1(&tmp_sum, vred, 1);
        sum_values = (long long)tmp_sum;

        for (; i < n; ++i) {
            sum_values += (long long)values[i];
        }
    }

    long long base = sum_values;
    for (int i = 0; i < n; ++i) {
        int p = up[i * levels];
        if (p >= 0 && p < n && values[i] > values[p]) {
            base -= (long long)values[p];
        }
    }

    level_sum[0] = base;
    total += base;

    for (int lv = 1; lv < levels; ++lv) {
        long long acc = 0;
        for (int i = 0; i < n; ++i) {
            int prev = up[i * levels + lv - 1];
            int anc = -1;
            if (prev >= 0 && prev < n) {
                anc = up[prev * levels + lv - 1];
            }
            up[i * levels + lv] = anc;

            if (anc >= 0 && anc < n && ((i + lv) % 3 == 0)) {
                acc += (long long)values[i] - values[anc];
            } else if (prev >= 0 && prev < n) {
                acc += values[prev];
            } else {
                acc += values[i] / 2;
            }
        }
        level_sum[lv] = acc;
        total += acc;
    }

    int last = levels - 1;
    for (int i = 0; i < n; i += 2) {
        int anc = up[i * levels + last];
        if (anc >= 0 && anc < n) {
            total += (long long)values[i] + values[anc];
        } else {
            total -= values[i];
        }
    }

    return total;
}
