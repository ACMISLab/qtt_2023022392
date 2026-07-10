/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6316
 * Dataset record id: teacher::codenet_34a1015efa9a176e_variant_a::skeleton_first_v1
 * sample_id: codenet_34a1015efa9a176e_variant_a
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
long long aggregate_strided_scores(const int *values, int *active, int *score, int n, int penalty) {
    long long total = 0;
    for (int i = 2; i < n; ++i) {
        if (!active[i]) continue;
        int pivot = values[i];
        int local_sum = 0;
        int keep_count = 0;
        for (int k = i + i; k < n; k += i) {
            int x = values[k];
            local_sum += x;
            if (x >= pivot) {
                score[k] += x - pivot;
                ++keep_count;
            } else {
                active[k] = 0;
            }
        }
        score[i] += local_sum - keep_count * penalty;
        total += score[i];
    }
    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long aggregate_strided_scores(const int *values, int *active, int *score, int n, int penalty)
{
    long long total = 0;

    for (int i = 2; i < n; ++i) {
        if (!active[i]) {
            continue;
        }

        int pivot = values[i];
        int local_sum = 0;
        int keep_count = 0;

        int k0 = i + i;
        if (k0 < n) {
            int count = (n - k0 + i - 1) / i;
            ptrdiff_t byte_stride = (ptrdiff_t)i * (ptrdiff_t)sizeof(int32_t);

            size_t vl = __riscv_vsetvl_e32m1((size_t)count);
            vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vl);

            int off = 0;
            int limit = (count / (int)vl) * (int)vl;
            for (; off < limit; off += (int)vl) {
                int idx = k0 + off * i;

                const int32_t *vptr = (const int32_t *)(const void *)(values + idx);
                int32_t *aptr = (int32_t *)(void *)(active + idx);
                int32_t *sptr = (int32_t *)(void *)(score + idx);

                vint32m1_t vx = __riscv_vlse32_v_i32m1(vptr, byte_stride, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vx, vl);

                vbool32_t mkeep = __riscv_vmsge_vx_i32m1_b32(vx, pivot, vl);

                vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                vint32m1_t vinc = __riscv_vmerge_vvm_i32m1(vzero, vone, mkeep, vl);
                vcnt = __riscv_vadd_vv_i32m1(vcnt, vinc, vl);

                vint32m1_t vsc = __riscv_vlse32_v_i32m1(sptr, byte_stride, vl);
                vint32m1_t vdelta = __riscv_vsub_vx_i32m1(vx, pivot, vl);
                vint32m1_t vnew = __riscv_vadd_vv_i32m1(vsc, vdelta, vl);
                __riscv_vsse32_v_i32m1_m(mkeep, sptr, byte_stride, vnew, vl);

                vbool32_t mdrop = __riscv_vmnot_m_b32(mkeep, vl);
                __riscv_vsse32_v_i32m1_m(mdrop, aptr, byte_stride, vzero, vl);
            }

            vint32m1_t vinit = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vsum_red = __riscv_vredsum_vs_i32m1_i32m1(vsum, vinit, vl);
            vint32m1_t vcnt_red = __riscv_vredsum_vs_i32m1_i32m1(vcnt, vinit, vl);

            local_sum += __riscv_vmv_x_s_i32m1_i32(vsum_red);
            keep_count += __riscv_vmv_x_s_i32m1_i32(vcnt_red);

            for (; off < count; ++off) {
                int k = k0 + off * i;
                int x = values[k];
                local_sum += x;
                if (x >= pivot) {
                    score[k] += x - pivot;
                    ++keep_count;
                } else {
                    active[k] = 0;
                }
            }
        }

        score[i] += local_sum - keep_count * penalty;
        total += (long long)score[i];
    }

    return total;
}
