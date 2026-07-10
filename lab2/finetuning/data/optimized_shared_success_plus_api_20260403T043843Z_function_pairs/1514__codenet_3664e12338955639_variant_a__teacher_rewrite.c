/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1514
 * Dataset record id: teacher::codenet_3664e12338955639_variant_a::grounded_direct_v1
 * sample_id: codenet_3664e12338955639_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int collect_strided_increase_runs(const int *data, int sample_count, int stride, int min_run_sum, int *run_end_indices, int *run_sums)
{
    if (!data || !run_end_indices || !run_sums || sample_count <= 1 || stride <= 0) {
        return 0;
    }

    int kept = 0;
    int run_sum = 0;
    int run_len = 0;
    int prev = data[0];

    for (int i = 1; i < sample_count; ++i) {
        int idx = i * stride;
        int cur = data[idx];

        if (cur > prev) {
            run_sum += cur - prev;
            run_len++;
        } else {
            if (run_len > 0 && run_sum >= min_run_sum) {
                run_end_indices[kept] = (i - 1) * stride;
                run_sums[kept] = run_sum;
                kept++;
            }
            run_sum = 0;
            run_len = 0;
        }

        prev = cur;
    }

    if (run_len > 0 && run_sum >= min_run_sum) {
        run_end_indices[kept] = (sample_count - 1) * stride;
        run_sums[kept] = run_sum;
        kept++;
    }

    return kept;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int collect_strided_increase_runs(const int *data, int sample_count, int stride, int min_run_sum, int *run_end_indices, int *run_sums)
{
    if (!data || !run_end_indices || !run_sums || sample_count <= 1 || stride <= 0) {
        return 0;
    }

    int kept = 0;
    int run_sum = 0;
    int run_len = 0;
    int prev = data[0];

    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);

    for (int i = 1; i < sample_count;) {
        const size_t vl = __riscv_vsetvl_e32m1((size_t)(sample_count - i));

        const int32_t *cur_base = (const int32_t *)data + (ptrdiff_t)i * (ptrdiff_t)stride;
        const int32_t *prev_base = (const int32_t *)data + (ptrdiff_t)(i - 1) * (ptrdiff_t)stride;

        const vint32m1_t vcur = __riscv_vlse32_v_i32m1(cur_base, byte_stride, vl);
        const vint32m1_t vprev = __riscv_vlse32_v_i32m1(prev_base, byte_stride, vl);
        const vbool32_t vinc = __riscv_vmsgt_vv_i32m1_b32(vcur, vprev, vl);

        const size_t inc_count = __riscv_vcpop_m_b32(vinc, vl);

        if (inc_count == 0) {
            if (run_len > 0 && run_sum >= min_run_sum) {
                run_end_indices[kept] = (i - 1) * stride;
                run_sums[kept] = run_sum;
                kept++;
            }
            run_sum = 0;
            run_len = 0;
            prev = data[(ptrdiff_t)(i + (int)vl - 1) * (ptrdiff_t)stride];
            i += (int)vl;
            continue;
        }

        if (inc_count == vl) {
            const vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vcur, vprev, vl);
            const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            const vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vdiff, vzero, vl);
            run_sum += (int)__riscv_vmv_x_s_i32m1_i32(vsum);
            run_len += (int)vl;
            prev = data[(ptrdiff_t)(i + (int)vl - 1) * (ptrdiff_t)stride];
            i += (int)vl;
            continue;
        }

        for (size_t lane = 0; lane < vl; ++lane) {
            const int gi = i + (int)lane;
            const int cur = data[(ptrdiff_t)gi * (ptrdiff_t)stride];

            if (cur > prev) {
                run_sum += cur - prev;
                run_len++;
            } else {
                if (run_len > 0 && run_sum >= min_run_sum) {
                    run_end_indices[kept] = (gi - 1) * stride;
                    run_sums[kept] = run_sum;
                    kept++;
                }
                run_sum = 0;
                run_len = 0;
            }

            prev = cur;
        }

        i += (int)vl;
    }

    if (run_len > 0 && run_sum >= min_run_sum) {
        run_end_indices[kept] = (sample_count - 1) * stride;
        run_sums[kept] = run_sum;
        kept++;
    }

    return kept;
}
