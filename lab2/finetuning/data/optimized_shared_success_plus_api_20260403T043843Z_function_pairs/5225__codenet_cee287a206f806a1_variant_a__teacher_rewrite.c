/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5225
 * Dataset record id: teacher::codenet_cee287a206f806a1_variant_a::grounded_direct_v1
 * sample_id: codenet_cee287a206f806a1_variant_a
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
int compact_stride_candidates(const int *values, int n, int *active, int *leaders, long long *leader_score)
{
    if (n <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        active[i] = values[i] > 0 ? 1 : 0;
    }

    int count = 0;
    for (int i = 0; i < n; ++i) {
        if (!active[i]) {
            continue;
        }

        leaders[count] = i;
        int step = values[i] % 7;
        if (step < 0) {
            step = -step;
        }
        step += 1;

        long long score = values[i];
        for (int j = i + step; j < n; j += step) {
            if (values[j] <= values[i]) {
                active[j] = 0;
            } else {
                score += (long long)(values[j] - values[i]);
                if ((j - i) > 3 * step && values[j] < values[i] + step) {
                    active[j] = 0;
                }
            }
        }

        leader_score[count] = score;
        ++count;
    }

    for (int i = 1; i < n; ++i) {
        if (active[i] && active[i - 1] && values[i] < values[i - 1]) {
            active[i] = 0;
        }
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compact_stride_candidates(const int *values, int n, int *active, int *leaders, long long *leader_score)
{
    if (n <= 0) {
        return 0;
    }

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t v = __riscv_vle32_v_i32m1(values + i, vl);
        vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(v, 0, vl);
        vint32m1_t v0 = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t v1 = __riscv_vmv_v_x_i32m1(1, vl);
        vint32m1_t vact = __riscv_vmerge_vvm_i32m1(v0, v1, mpos, vl);
        __riscv_vse32_v_i32m1(active + i, vact, vl);
        i += (int)vl;
    }

    int count = 0;
    for (int i = 0; i < n; ++i) {
        if (!active[i]) {
            continue;
        }

        leaders[count] = i;
        int pivot = values[i];
        int step = pivot % 7;
        if (step < 0) {
            step = -step;
        }
        step += 1;

        long long score = (long long)pivot;
        for (int j = i + step; j < n; j += step) {
            int vj = values[j];
            if (vj <= pivot) {
                active[j] = 0;
            } else {
                score += (long long)(vj - pivot);
                if ((j - i) > 3 * step && vj < pivot + step) {
                    active[j] = 0;
                }
            }
        }

        leader_score[count] = score;
        ++count;
    }

    for (int i = 1; i < n; ++i) {
        if (active[i] && active[i - 1] && values[i] < values[i - 1]) {
            active[i] = 0;
        }
    }

    return count;
}
