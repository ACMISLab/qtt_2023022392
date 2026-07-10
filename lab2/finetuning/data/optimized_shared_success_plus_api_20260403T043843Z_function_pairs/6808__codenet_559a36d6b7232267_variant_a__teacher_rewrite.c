/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6808
 * Dataset record id: teacher::codenet_559a36d6b7232267_variant_a::grounded_direct_v1
 * sample_id: codenet_559a36d6b7232267_variant_a
 * split: val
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
int encode_strided_runs(const int *input, int n, int stride,
                        int *run_values, int *run_counts, int max_runs,
                        long long *score) {
    if (score != 0) {
        *score = 0;
    }
    if (input == 0 || run_values == 0 || run_counts == 0 || score == 0) {
        return 0;
    }
    if (n <= 0 || stride <= 0 || max_runs <= 0) {
        return 0;
    }

    int run_total = 0;
    int current = input[0];
    int count = 1;

    if ((current & 1) == 0) {
        *score += current;
    } else {
        *score -= current;
    }

    for (int i = 1; i < n; ++i) {
        int v = input[i * stride];

        if ((v & 1) == 0) {
            *score += v;
        } else {
            *score -= v;
        }

        if (v == current) {
            ++count;
        } else {
            if (run_total < max_runs) {
                run_values[run_total] = current;
                run_counts[run_total] = count;
            }
            ++run_total;
            current = v;
            count = 1;
        }
    }

    if (run_total < max_runs) {
        run_values[run_total] = current;
        run_counts[run_total] = count;
    }
    ++run_total;

    int limit = run_total < max_runs ? run_total : max_runs;
    for (int r = 0; r < limit; ++r) {
        if (run_counts[r] > 1) {
            *score += (long long)run_values[r] * run_counts[r];
        } else if (run_values[r] > 0) {
            *score += run_values[r];
        }
    }

    return run_total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int encode_strided_runs(const int *input, int n, int stride, int *run_values, int *run_counts, int max_runs, long long *score)
{
    if (score != 0) {
        *score = 0;
    }
    if (input == 0 || run_values == 0 || run_counts == 0 || score == 0) {
        return 0;
    }
    if (n <= 0 || stride <= 0 || max_runs <= 0) {
        return 0;
    }

    int run_total = 0;
    const int *p = input;
    int current = *p;
    int count = 1;

    ptrdiff_t step = (ptrdiff_t)stride;
    p += step;
    for (int i = 1; i < n; ++i, p += step) {
        int v = *p;
        if (v == current) {
            ++count;
        } else {
            if (run_total < max_runs) {
                run_values[run_total] = current;
                run_counts[run_total] = count;
            }
            ++run_total;
            current = v;
            count = 1;
        }
    }

    if (run_total < max_runs) {
        run_values[run_total] = current;
        run_counts[run_total] = count;
    }
    ++run_total;

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    size_t nn = (size_t)n;
    size_t vlmax = __riscv_vsetvl_e32m1(nn);

    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    for (size_t i = 0; i < nn; ) {
        size_t vl = __riscv_vsetvl_e32m1(nn - i);
        const int *base = input + (ptrdiff_t)i * (ptrdiff_t)stride;
        vint32m1_t vv = __riscv_vlse32_v_i32m1(base, byte_stride, vl);

        vint32m1_t vand1 = __riscv_vand_vx_i32m1(vv, 1, vl);
        vbool32_t meven = __riscv_vmseq_vx_i32m1_b32(vand1, 0, vl);

        vint32m1_t vneg = __riscv_vneg_v_i32m1(vv, vl);
        vint32m1_t vsigned = __riscv_vmerge_vvm_i32m1(vneg, vv, meven, vl);

        vint64m2_t vwide = __riscv_vsext_vf2_i64m2(vsigned, vl);
        vacc = __riscv_vadd_vv_i64m2(vacc, vwide, vl);
        i += vl;
    }

    int limit = run_total < max_runs ? run_total : max_runs;
    size_t lim = (size_t)limit;
    for (size_t r = 0; r < lim; ) {
        size_t vl = __riscv_vsetvl_e32m1(lim - r);

        vint32m1_t vval = __riscv_vle32_v_i32m1((const int32_t *)(const void *)(run_values + r), vl);
        vint32m1_t vcnt = __riscv_vle32_v_i32m1((const int32_t *)(const void *)(run_counts + r), vl);

        vbool32_t m_gt1 = __riscv_vmsgt_vx_i32m1_b32(vcnt, 1, vl);
        vbool32_t m_pos = __riscv_vmsgt_vx_i32m1_b32(vval, 0, vl);

        vint64m2_t vmul = __riscv_vwmul_vv_i64m2(vval, vcnt, vl);
        vint64m2_t vval_w = __riscv_vsext_vf2_i64m2(vval, vl);
        vint64m2_t vzero = __riscv_vmv_v_x_i64m2(0, vl);

        vint64m2_t vcontrib = __riscv_vmerge_vvm_i64m2(vzero, vval_w, m_pos, vl);
        vcontrib = __riscv_vmerge_vvm_i64m2(vcontrib, vmul, m_gt1, vl);

        vacc = __riscv_vadd_vv_i64m2(vacc, vcontrib, vl);
        r += vl;
    }

    vint64m1_t vzero1 = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero1, vlmax);
    int64_t total = __riscv_vmv_x_s_i64m1_i64(vred);
    *score += (long long)total;

    return run_total;
}
