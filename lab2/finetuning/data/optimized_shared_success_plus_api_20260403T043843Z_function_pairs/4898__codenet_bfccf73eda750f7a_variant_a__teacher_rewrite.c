/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4898
 * Dataset record id: teacher::codenet_bfccf73eda750f7a_variant_a::grounded_direct_v1
 * sample_id: codenet_bfccf73eda750f7a_variant_a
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
int reduce_strided_triangle_signal(const int *arr, int n, int stride, long long *accum) {
    if (arr == 0 || accum == 0 || n <= 0 || stride <= 0) {
        return -1;
    }

    long long total = 0;
    int hits = 0;

    for (int i = 0; i < n; i += stride) {
        long long ai = (long long)*(arr + i);
        long long ai2 = ai * ai;
        long long local_best = 0;

        for (int j = i + stride; j < n; j += stride) {
            long long bj = (long long)*(arr + j);
            long long target = ai2 + bj * bj;

            for (int k = 0; k < n; k += stride) {
                if (k == i || k == j) {
                    continue;
                }

                long long ck = (long long)*(arr + k);
                long long ck2 = ck * ck;

                if (target == ck2) {
                    hits++;
                    if (ck2 > local_best) {
                        local_best = ck2;
                    }
                } else if (target > ck2) {
                    long long gap = target - ck2;
                    if (gap <= 9) {
                        total += gap;
                    }
                }
            }
        }

        total += local_best;
    }

    *accum = total;
    return hits;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_strided_triangle_signal(const int *arr, int n, int stride, long long *accum)
{
    if (arr == 0 || accum == 0 || n <= 0 || stride <= 0) {
        return -1;
    }

    int m_count = (n - 1) / stride + 1;
    int64_t squares[m_count];
    for (int m = 0; m < m_count; ++m) {
        int64_t v = (int64_t)arr[m * stride];
        squares[m] = v * v;
    }

    int64_t total = 0;
    int hits = 0;
    size_t vlmax = __riscv_vsetvlmax_e64m1();
    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vlmax);

    for (int mi = 0; mi < m_count; ++mi) {
        int64_t ai2 = squares[mi];
        int64_t local_best = 0;

        for (int mj = mi + 1; mj < m_count; ++mj) {
            int64_t target = ai2 + squares[mj];

            vint64m1_t vgap_acc = vzero;
            vint64m1_t vhit_acc = vzero;

            int mk = 0;
            while (mk < m_count) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(m_count - mk));

                vuint64m1_t vid = __riscv_vid_v_u64m1(vl);
                vuint64m1_t idx = __riscv_vadd_vx_u64m1(vid, (uint64_t)mk, vl);
                vbool64_t m_skip_mi =
                    __riscv_vmseq_vx_u64m1_b64(idx, (uint64_t)mi, vl);
                vbool64_t m_skip_mj =
                    __riscv_vmseq_vx_u64m1_b64(idx, (uint64_t)mj, vl);
                vbool64_t m_skip = __riscv_vmor_mm_b64(m_skip_mi, m_skip_mj, vl);
                vbool64_t m_keep = __riscv_vmnot_m_b64(m_skip, vl);

                vint64m1_t vck2 = __riscv_vle64_v_i64m1(&squares[mk], vl);
                vbool64_t m_eq = __riscv_vmseq_vx_i64m1_b64(vck2, target, vl);
                m_eq = __riscv_vmand_mm_b64(m_keep, m_eq, vl);
                vhit_acc = __riscv_vadd_vx_i64m1_m(m_eq, vhit_acc, 1, vl);

                vbool64_t m_lt = __riscv_vmslt_vx_i64m1_b64(vck2, target, vl);
                m_lt = __riscv_vmand_mm_b64(m_keep, m_lt, vl);
                vint64m1_t vgap = __riscv_vsub_vv_i64m1(__riscv_vmv_v_x_i64m1(target, vl), vck2, vl);
                vbool64_t m_gap = __riscv_vmsle_vx_i64m1_b64(vgap, 9, vl);
                m_gap = __riscv_vmand_mm_b64(m_lt, m_gap, vl);
                vgap_acc = __riscv_vadd_vv_i64m1_m(m_gap, vgap_acc, vgap, vl);

                mk += (int)vl;
            }

            int64_t gaps = __riscv_vmv_x_s_i64m1_i64(__riscv_vredsum_vs_i64m1_i64m1(vgap_acc, vzero, vlmax));
            int64_t hit_cnt = __riscv_vmv_x_s_i64m1_i64(__riscv_vredsum_vs_i64m1_i64m1(vhit_acc, vzero, vlmax));

            total += gaps;
            hits += (int)hit_cnt;
            if (hit_cnt != 0 && target > local_best) {
                local_best = target;
            }
        }

        total += local_best;
    }

    *accum = (long long)total;
    return hits;
}
